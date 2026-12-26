export function retentionDays(value = '365') {
  if (!/^[1-9]\d{0,2}$/.test(value) || Number(value) > 365) {
    throw new Error('VISITS_RETENTION_DAYS 应为 1 到 365 之间的整数');
  }
  return Number(value);
}

const cutoff = days => Date.now() - days * 86400000;

export function purge(batch, days) {
  return batch([['DELETE FROM visits WHERE visited_at < ?', cutoff(days)]]);
}

function beijing(time) {
  return new Date(time + 8 * 3600000).toISOString().slice(0, 19).replace('T', ' ');
}

function escape(value) {
  return String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

export async function report(batch, days) {
  const since = cutoff(days);
  const [[stats], rows] = await batch([
    ['SELECT COUNT(*) AS views, COUNT(DISTINCT ip) AS ips FROM visits WHERE visited_at >= ?', since],
    [`SELECT visited_at, ip, path FROM visits WHERE visited_at >= ?
      ORDER BY visited_at DESC, rowid DESC LIMIT 100`, since]
  ]);

  const entries = rows.map(row => `<tr>
    <td>${beijing(row.visited_at)}</td><td>${escape(row.ip)}</td><td>${escape(row.path)}</td>
  </tr>`).join('');
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex,nofollow">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>博客访问记录</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;max-width:980px;padding:clamp(18px,5vw,56px);color:#142e40;font:16px/1.65 system-ui,sans-serif}
h1{margin:0;font-size:30px}
p{margin:4px 0;color:#526979;font-size:14px}
dl{display:flex;gap:15%;padding:20px 26px;border-radius:12px;background:#082336;color:#b9dbe5;margin:28px 0}
dd{margin:0;color:#65e8d8;font-size:32px;font-weight:650}
table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:14px}
caption{font-size:19px;font-weight:650;padding-bottom:12px;text-align:left}
th,td{text-align:left;vertical-align:top;overflow-wrap:anywhere;border-bottom:1px solid #dce6eb;padding:11px 10px 11px 0}
th{color:#526979}
th:first-child{width:28%}
th:nth-child(2){width:30%}
td{font-variant-numeric:tabular-nums}
@media(max-width:600px){table{font-size:13px}th:first-child{width:32%}dl{gap:10%;padding:14px 18px}}
</style>
</head>
<body>
<h1>博客访问记录</h1>
<p>最近 ${days} 天 · 北京时间 ${beijing(Date.now())} 更新</p>
<dl><div><dt>浏览量</dt><dd>${stats.views}</dd></div><div><dt>不同 IP 数</dt><dd>${stats.ips}</dd></div></dl>
<table>
<caption>最近访问${stats.views > rows.length ? ' · 仅列出最新 100 条' : ''}</caption>
<thead><tr><th>访问时间</th><th>IP 地址</th><th>页面路径</th></tr></thead>
<tbody>${entries || '<tr><td colspan="3">暂无访问记录</td></tr>'}</tbody>
</table>
</body>
</html>`;
}
