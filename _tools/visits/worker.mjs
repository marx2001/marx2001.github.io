import { timingSafeEqual } from 'node:crypto';
import { isIP } from 'node:net';
import { purge, report, retentionDays } from './report.mjs';

export const privateHeaders = {
  'Cache-Control': 'no-store',
  'X-Robots-Tag': 'noindex, nofollow',
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'X-Frame-Options': 'DENY'
};

const maxBytes = 2048;
async function pagePath(request) {
  if (!request.body || Number(request.headers.get('content-length')) > maxBytes) return null;
  const bytes = new Uint8Array(maxBytes);
  let size = 0;
  for await (const chunk of request.body) {
    if (size + chunk.length > maxBytes) return null;
    bytes.set(chunk, size);
    size += chunk.length;
  }

  const data = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.subarray(0, size)));
  if (data?.type !== 'view' || typeof data.path !== 'string' || Object.keys(data).length !== 2) return null;
  if (/%2f/i.test(data.path)) return null;
  const path = decodeURIComponent(data.path);
  if (path.length > 512 || !/^\/[\p{L}\p{N}\p{M}_. ~+/-]*$/u.test(path) || path.includes('//')) return null;
  if (path.split('/').some(part => part.startsWith('.') || part.endsWith('.') || part !== part.trim())) return null;
  return path;
}

export async function record(request, origin, ip, batch) {
  const headers = { ...privateHeaders, Vary: 'Origin' };
  const reply = status => Response.json({ ok: status === 200 }, { status, headers });
  if (!origin || request.headers.get('origin') !== origin) return reply(403);
  headers['Access-Control-Allow-Origin'] = origin;
  if (request.method === 'OPTIONS') {
    const method = request.headers.get('access-control-request-method');
    const requested = request.headers.get('access-control-request-headers') || '';
    if (method !== 'POST' || (requested && requested.toLowerCase() !== 'content-type')) return reply(403);
    headers['Access-Control-Allow-Methods'] = 'POST';
    headers['Access-Control-Allow-Headers'] = 'Content-Type';
    return new Response(null, { status: 204, headers });
  }
  if (request.method !== 'POST') return reply(405);
  if (!/^application\/json(?:\s*;\s*charset=utf-8)?$/i.test(request.headers.get('content-type'))) return reply(415);
  if (!ip || !isIP(ip) || ip.includes('%')) return reply(400);
  const path = await pagePath(request).catch(() => null);
  if (!path) return reply(400);

  await batch([['INSERT INTO visits (visited_at, ip, path) VALUES (?, ?, ?)', Date.now(), ip, path]]);
  return reply(200);
}

function database(db) {
  return async queries => {
    const statements = queries.map(([sql, ...args]) => db.prepare(sql).bind(...args));
    const result = await db.batch(statements);
    return result.map(item => item.results);
  };
}

async function admin(request, env) {
  const secret = env.ADMIN_SECRET;
  if (!/^[a-f0-9]{64}$/i.test(secret || '')) {
    return new Response(null, { status: 403, headers: privateHeaders });
  }
  const encoder = new TextEncoder();
  const expected = encoder.encode('Basic ' + btoa('admin:' + secret));
  const supplied = encoder.encode(request.headers.get('authorization') || '');
  if (supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) {
    return new Response(null, {
      status: 401,
      headers: { ...privateHeaders, 'WWW-Authenticate': 'Basic realm="Blog visits"' }
    });
  }
  const html = await report(database(env.DB), retentionDays(env.VISITS_RETENTION_DAYS));
  return new Response(html, {
    headers: { ...privateHeaders, 'Content-Type': 'text/html; charset=utf-8' }
  });
}

export default {
  async fetch(request, env) {
    try {
      const url = new URL(request.url);
      if (url.protocol !== 'https:' || /[?#]/.test(request.url)) {
        return new Response(null, { status: 400, headers: privateHeaders });
      }
      if (url.pathname === '/admin' && request.method === 'GET') return await admin(request, env);
      if (url.pathname !== '/api/visits') return new Response(null, { status: 404, headers: privateHeaders });

      const origin = env.SITE_ORIGIN;
      if (!origin?.startsWith('https://') || new URL(origin).origin !== origin) {
        return new Response(null, { status: 403, headers: privateHeaders });
      }
      return await record(request, origin, request.headers.get('CF-Connecting-IP'), database(env.DB));
    } catch {
      return Response.json({ ok: false }, { status: 500, headers: privateHeaders });
    }
  },

  async scheduled(controller, env) {
    await purge(database(env.DB), retentionDays(env.VISITS_RETENTION_DAYS));
  }
};
