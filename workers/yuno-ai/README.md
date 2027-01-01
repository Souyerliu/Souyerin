# Yuno AI Cloudflare Worker 代理

用于为 Souyersblog 文章页「问问 Yuno AI」提供流式问答代理（文字 + KaTeX 公式 + 多轮追问）。

## 1. 本地调试

在 `workers/yuno-ai/` 目录下创建 `.dev.vars`（不要提交到 Git）：

```env
AI_API_KEY=你的_DeepSeek_API_Key
```

启动本地 Worker：

```powershell
cd workers/yuno-ai
npx wrangler dev
```

健康检查：

```powershell
curl http://127.0.0.1:8787/health
```

## 2. 线上部署

首次使用需先登录 Cloudflare：

```powershell
cd workers/yuno-ai
npx wrangler login
```

写入生产环境 Secret（不会保存在 `wrangler.toml` 中）：

```powershell
npx wrangler secret put AI_API_KEY
```

部署 Worker（`wrangler.toml` 已配置绑定 `yuno-ai.souyerin.top`，Cloudflare 会自动创建 DNS 记录与 HTTPS 证书）：

```powershell
npx wrangler deploy
```

> 如果你的模型网关地址或模型 ID 与默认值不同，可在 `workers/yuno-ai/wrangler.toml` 的 `[vars]` 中调整 `AI_API_BASE` 和 `AI_MODEL` 后重新部署。

## 3. 接口说明

* `GET /health`：健康检查，返回 `{ "ok": true, "model": "deepseek-flash" }`
* `POST /api/yuno-ask`：流式问答（`text/event-stream`）
  * 仅允许 `ALLOWED_ORIGINS` 白名单来源跨域访问
  * 默认单 IP 每 60 秒最多 10 次请求
  * 输出归一化 SSE：`data: {"delta":"..."}\n\n` 与 `data: [DONE]\n\n`
