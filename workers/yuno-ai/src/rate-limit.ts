import type { Env } from "./types.ts";

interface Bucket {
  timestamps: number[];
}

const memoryBuckets = new Map<string, Bucket>();

export function clearMemoryRateLimiter(): void {
  memoryBuckets.clear();
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  const parsed = Number.parseInt(raw ?? "", 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

export function getClientKey(request: Request): string {
  const cfIp = request.headers.get("CF-Connecting-IP");
  if (cfIp) return cfIp.trim();
  const forwarded = request.headers.get("X-Forwarded-For");
  if (forwarded) return forwarded.split(",")[0]?.trim() || "unknown";
  return "local";
}

export async function checkRateLimit(
  request: Request,
  env: Env,
  now = Date.now(),
): Promise<{ allowed: boolean; retryAfterSeconds: number }> {
  const key = getClientKey(request);

  if (env.RATE_LIMITER) {
    const result = await env.RATE_LIMITER.limit({ key });
    return {
      allowed: result.success,
      retryAfterSeconds: parsePositiveInt(env.RATE_LIMIT_WINDOW_SECONDS, 60),
    };
  }

  const maxRequests = parsePositiveInt(env.RATE_LIMIT_MAX_REQUESTS, 10);
  const windowSeconds = parsePositiveInt(env.RATE_LIMIT_WINDOW_SECONDS, 60);
  const windowMs = windowSeconds * 1000;
  const cutoff = now - windowMs;

  const existing = memoryBuckets.get(key);
  const active = existing ? existing.timestamps.filter((ts) => ts > cutoff) : [];

  if (active.length >= maxRequests) {
    const oldest = active[0] ?? now;
    const retryAfterSeconds = Math.max(1, Math.ceil((oldest + windowMs - now) / 1000));
    memoryBuckets.set(key, { timestamps: active });
    return { allowed: false, retryAfterSeconds };
  }

  active.push(now);
  memoryBuckets.set(key, { timestamps: active });

  // Prevent unbounded growth in long-lived isolates
  if (memoryBuckets.size > 1000) {
    for (const [bucketKey, bucket] of memoryBuckets.entries()) {
      const remaining = bucket.timestamps.filter((ts) => ts > cutoff);
      if (remaining.length === 0) {
        memoryBuckets.delete(bucketKey);
      } else {
        bucket.timestamps = remaining;
      }
    }
  }

  return { allowed: true, retryAfterSeconds: 0 };
}
