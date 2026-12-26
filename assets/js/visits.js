(() => {
  const notice = document.querySelector('.visit-notice');
  const local = location.hostname === '127.0.0.1' && location.port === '4190';
  const endpoint = local ? '/api/visits' : document.currentScript.dataset.endpoint.trim();
  if (!notice || !endpoint || (!local && !endpoint.startsWith('https://'))) return;
  // A preview or mirror must never send records to the production endpoint.
  if (!local && location.hostname !== 'marx2001.github.io') return;
  if (navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
  const button = notice.querySelector('button');
  const key = 'blog.stats.off';
  let off;
  try { off = localStorage.getItem(key) === '1'; } catch { return; }
  const refresh = () => { button.textContent = off ? '已关闭 · 开启' : '关闭统计'; };
  notice.hidden = false;
  refresh();
  button.onclick = () => {
    try {
      localStorage.setItem(key, off ? '0' : '1');
      off = !off;
      refresh();
    } catch { button.textContent = '浏览器无法保存设置'; }
  };
  function record() {
    if (document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', record);
    if (off) return;
    // No query, hash, nickname, cookies, persistent ID or reading history.
    fetch(endpoint, {
      method: 'POST', credentials: 'omit', referrerPolicy: 'origin',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({type:'view',path:location.pathname}),
      keepalive:true, cache:'no-store', redirect:'error'
    }).catch(() => {});
  }
  if (document.visibilityState === 'visible') record();
  else document.addEventListener('visibilitychange', record);
})();
