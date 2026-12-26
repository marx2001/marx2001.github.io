# 博客访问记录

报表列出总浏览量、不同 IP 数和最近 100 条访问。每次收到有效的浏览请求记一条，重复访问也会计数。多个访客可能共用一个 IP。

浏览器开启 Do Not Track、Global Privacy Control，或曾在旧版页脚关闭统计时，不发送记录。

## 本地查看

在博客根目录用 Node.js 24 运行，首个参数是已经生成的静态网站目录，第二个参数是仓库和网站目录之外的个人私有目录。示例使用 PowerShell。

```powershell
node _tools/visits/local.mjs .\_site "$env:LOCALAPPDATA\MrX-Blog-Visits" 4190
```

打开 [本地预览](http://127.0.0.1:4190/)。在文件管理器打开 `%LOCALAPPDATA%\MrX-Blog-Visits\report.html`，刷新文件即可查看最新访问。该文件和同目录的 `visits.sqlite` 仅保存在本机，服务只绑定 `127.0.0.1`，预览的访问 IP 均为回环地址。启动命令可省略端口，默认 4190。[Node.js 内置 SQLite](https://nodejs.org/api/sqlite.html)

## 线上启用

线上需要单独部署 Worker。保持博客的 `visits_endpoint` 为空即可关闭线上采集。上线时在 `_tools/visits` 下使用已登录的 Wrangler。

1. 执行 `wrangler d1 create blog-visits`，复制 `wrangler.toml.example` 为 `wrangler.toml`。将 `database_id` 换成返回的 ID，将 `SITE_ORIGIN` 设为博客实际 HTTPS 来源，省略路径和末尾斜杠。
2. 执行 `wrangler d1 execute blog-visits --remote --file=./schema.sql` 创建表，再执行 `wrangler deploy`。[D1 配置和部署](https://developers.cloudflare.com/d1/get-started/)
3. 用密码管理器生成并保存 64 位随机十六进制字符串，执行 `wrangler secret put ADMIN_SECRET`，在交互提示中输入。密钥仅交给 Worker。未配置有效密钥时，后台拒绝访问。[Worker Secret](https://developers.cloudflare.com/workers/configuration/secrets/)
4. 打开 Worker 的 HTTPS 地址加 `/admin`，以用户名 `admin` 和上述密钥登录。确认报表可用后，将博客 `_config.yml` 中的 `visits_endpoint` 设为 Worker 的完整 HTTPS 地址加 `/api/visits`，重新发布博客。

## 记录范围与保存期限

`POST /api/visits` 接收 `application/json`，请求体示例为 `{"type":"view","path":"/graph/"}`。只保存服务端时间、IP 和页面路径，时间按北京时间显示。接口拒绝查询串、片段、额外字段和未配置的来源。IP 取自本机套接字或 Cloudflare 提供的 `CF-Connecting-IP`。来源校验用于限制浏览器跨域调用，访问计数仍可能受到自动请求影响。[Cloudflare 请求头](https://developers.cloudflare.com/fundamentals/reference/http-headers/#cf-connecting-ip)

访问记录默认保留 365 天，报表汇总该时段的全部记录，明细显示最新 100 条。通过本地环境变量或 Worker 的 `VISITS_RETENTION_DAYS` 设置 1 至 365 天，并重启本地服务或重新部署 Worker。每小时清理一次过期记录，本地服务停止时暂停清理，下次启动立即清理并重建报表。线上 D1 备份另按平台历史恢复期限保留。[定时任务](https://developers.cloudflare.com/workers/configuration/cron-triggers/) · [D1 历史恢复](https://developers.cloudflare.com/d1/reference/time-travel/)
