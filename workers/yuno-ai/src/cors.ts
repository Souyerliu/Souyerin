const DEFAULT_ALLOWED_ORIGINS = [
  "https://souyerin.top",
  "https://www.souyerin.top",
  "https://souyerin.netlify.app",
  "http://localhost:4321",
  "http://127.0.0.1:4321",
];

export function parseAllowedOrigins(raw?: string): Set<string> {
  if (!raw || raw.trim().length === 0) {
    return new Set(DEFAULT_ALLOWED_ORIGINS);
  }
  const items = raw
    .split(",")
    .map((item) => item.trim().replace(/\/+$/, ""))
    .filter(Boolean);
  return new Set(items.length > 0 ? items : DEFAULT_ALLOWED_ORIGINS);
}

export function isOriginAllowed(origin: string | null, allowed: Set<string>): boolean {
  if (!origin) return false;
  return allowed.has(origin.replace(/\/+$/, ""));
}

export function buildCorsHeaders(origin: string | null, allowed: Set<string>): Headers {
  const headers = new Headers({
    Vary: "Origin",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
  });
  if (origin && isOriginAllowed(origin, allowed)) {
    headers.set("Access-Control-Allow-Origin", origin);
  }
  return headers;
}
