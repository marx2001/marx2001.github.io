import { createServer } from 'node:http';
import { DatabaseSync } from 'node:sqlite';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { join, relative, resolve, isAbsolute, sep, extname } from 'node:path';
import {
  createReadStream, existsSync, mkdirSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync
} from 'node:fs';
import { privateHeaders, record } from './worker.mjs';
import { purge, report, retentionDays } from './report.mjs';

const [siteArg, stateArg, portArg = '4190'] = process.argv.slice(2);
const port = Number(portArg);
if (!siteArg || !stateArg || !Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('用法 node _tools/visits/local.mjs <siteDir> <stateDir> [port]');
}

function contains(parent, child) {
  const rel = relative(parent, child);
  return rel !== '..' && !rel.startsWith('..' + sep) && !isAbsolute(rel);
}

const root = realpathSync(siteArg);
if (!existsSync(join(root, 'index.html')) || ['.git', '_config.yml', '_posts'].some(name => existsSync(join(root, name)))) {
  throw new Error('请将 siteDir 指向 Jekyll 生成的静态站点目录');
}
const project = realpathSync(fileURLToPath(new URL('../../', import.meta.url)));
function checkState(path) {
  if (contains(root, path) || contains(project, path) || contains(path, root)) {
    throw new Error('请在博客仓库和站点目录外单独指定私有目录');
  }
}
checkState(resolve(stateArg));
mkdirSync(stateArg, { recursive: true, mode: 0o700 });
const state = realpathSync(stateArg);
checkState(state);

const days = retentionDays(process.env.VISITS_RETENTION_DAYS);
const db = new DatabaseSync(join(state, 'visits.sqlite'));
db.exec('PRAGMA secure_delete=ON');
db.exec(readFileSync(new URL('./schema.sql', import.meta.url), 'utf8'));
const batch = queries => queries.map(([sql, ...args]) => db.prepare(sql).all(...args));

const dashboard = join(state, 'report.html');
async function updateReport() {
  const html = await report(batch, days);
  writeFileSync(dashboard + '.new', html, { mode: 0o600 });
  renameSync(dashboard + '.new', dashboard);
}

async function housekeeping() {
  await purge(batch, days);
  await updateReport();
}
await housekeeping();
setInterval(housekeeping, 3600000).unref();

const mime = new Map(Object.entries({
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.xml': 'application/xml',
  '.txt': 'text/plain; charset=utf-8', '.svg': 'image/svg+xml', '.webp': 'image/webp',
  '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.gif': 'image/gif',
  '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.pdf': 'application/pdf'
}));

function staticFile(path) {
  if (!path.startsWith('/') || path.includes('//') || /[%\\:*?"<>|\x00-\x1f]/.test(path)) return null;
  const parts = path.split('/').slice(1);
  if (parts.some(part => part.startsWith('.') || /[. ]$/.test(part))) return null;
  const base = join(root, ...parts);
  if (!contains(root, base)) return null;
  const options = path.endsWith('/') ? [join(base, 'index.html')] : [base, base + '.html', join(base, 'index.html')];
  for (const option of options) {
    if (!existsSync(option)) continue;
    const file = realpathSync(option);
    if (!contains(root, file)) return null;
    const stat = statSync(file);
    if (stat.isFile()) return { file, size: stat.size };
  }
  return null;
}

// An opt-in directory outside the site and repository contains the local review
// catalog and its MP4s. Only exact catalog keys can be requested, never paths.
const catalogFile = resolve(root, '..', 'lesson-media.json');
const clips = new Map();
let mediaRoot;
if (existsSync(catalogFile)) {
  try {
    const config = JSON.parse(readFileSync(catalogFile, 'utf8'));
    mediaRoot = realpathSync(config.directory);
    checkState(mediaRoot);
    if (contains(mediaRoot, project) || contains(mediaRoot, state)) throw Error('Use a dedicated video directory');
    for (const [key, value] of Object.entries(config.clips)) {
      if (!/^[a-z0-9-]+$/.test(key) || extname(value.file) !== '.mp4') throw Error('Invalid media entry');
      const file = resolve(mediaRoot, value.file);
      if (!contains(mediaRoot, file)) throw Error('Invalid media path');
      clips.set(key, {...value, key, file});
    }
  } catch {
    clips.clear();
    console.warn('视频目录不可用，继续预览文章。');
  }
}

async function lesson(path, req, res, fail) {
  const match = /^\/api\/lessons\/([a-z0-9-]+)\.(mp4|json)$/.exec(path);
  const clip = match && clips.get(match[1]);
  if (!clip || (req.headers['sec-fetch-site'] && !['same-origin', 'none'].includes(req.headers['sec-fetch-site']))) return fail(404);
  const headers = { ...privateHeaders, 'Cross-Origin-Resource-Policy':'same-origin' };
  const head = req.method === 'HEAD';
  if (match[2] === 'json') {
    const list = [clip.key, ...(clip.more || [])].map(k => clips.get(k)).filter(Boolean)
      .map(({key, title, cues, special, page, pages}) => ({key, title, cues, special, page, pages}));
    const body = Buffer.from(JSON.stringify({chapter:clip.chapter, clips:list}));
    res.writeHead(200, {...headers,'Content-Type':'application/json; charset=utf-8','Content-Length':body.length});
    return res.end(head ? undefined : body);
  }
  if (!existsSync(clip.file)) return fail(404);
  const file = realpathSync(clip.file);
  if (!contains(mediaRoot, file) || extname(file) !== '.mp4') return fail(404);
  const stat = statSync(file);
  if (!stat.isFile() || stat.size < 1) return fail(404);
  return streamVideo(file, stat.size, req, res, headers);
}

async function streamVideo(file, size, req, res, headers) {
  let start = 0, end = size - 1;
  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (m && (m[1] || m[2])) {
      start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]));
      if (m[1] && m[2]) end = Math.min(end, Number(m[2]));
    } else start = size;
    if (start > end) return res.writeHead(416, {...headers,'Content-Range':'bytes */'+size}).end();
    headers['Content-Range'] = 'bytes ' + start + '-' + end + '/' + size;
  }
  res.writeHead(range ? 206 : 200, {...headers,'Content-Type':'video/mp4','Accept-Ranges':'bytes','Content-Length':end-start+1});
  if (req.method === 'HEAD') return res.end();
  await pipeline(createReadStream(file, {start,end}), res);
}

const hosts = new Set(['127.0.0.1:' + port, 'localhost:' + port]);
const server = createServer(async (req, res) => {
  const fail = status => res.writeHead(status, privateHeaders).end();
  try {
    if (!hosts.has(req.headers.host)) return fail(403);
    const raw = req.url.split('?')[0];
    let path;
    try {
      path = decodeURIComponent(raw);
    } catch {
      return fail(400);
    }
    if (path === '/api/visits') {
      if (req.url !== path) return fail(400);
      if (req.method !== 'POST' && req.method !== 'OPTIONS') return fail(405);
      const origin = 'http://' + req.headers.host;
      const request = new Request(origin + path, {
        method: req.method, headers: req.headers, body: Readable.toWeb(req), duplex: 'half'
      });
      const response = await record(request, origin, req.socket.remoteAddress, batch);
      if (response.status === 200) await updateReport();
      res.writeHead(response.status, Object.fromEntries(response.headers));
      return res.end(Buffer.from(await response.arrayBuffer()));
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') return fail(405);
    if (path.startsWith('/api/lessons/')) return await lesson(path, req, res, fail);
    const page = staticFile(path);
    if (!page) return fail(404);
    if (extname(page.file) === '.mp4') {
      return await streamVideo(page.file, page.size, req, res, {...privateHeaders});
    }
    res.writeHead(200, {
      ...privateHeaders, 'Referrer-Policy': 'same-origin',
      'Content-Type': mime.get(extname(page.file).toLowerCase()) || 'application/octet-stream',
      'Content-Length': page.size
    });
    if (req.method === 'HEAD') return res.end();
    await pipeline(createReadStream(page.file), res);
  } catch {
    if (!res.headersSent) fail(500);
    else res.destroy();
  }
});

server.listen(port, '127.0.0.1', () => {
  console.log('本地预览 http://127.0.0.1:' + port + '/');
  console.log('私有报表 ' + dashboard);
});
