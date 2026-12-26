(() => {
  const local = location.hostname === '127.0.0.1' && location.port === '4190';
  const endpoint = local ? '/api/visits' : document.currentScript.dataset.endpoint.trim();
  if (!endpoint || (!local && !endpoint.startsWith('https://'))) return;
  // A preview or mirror must never send records to the production endpoint.
  if (!local && location.hostname !== 'marx2001.github.io') return;
  if (navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
  function record() {
    if (document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', record);
    // Preserve the opt-out saved by older versions of the site.
    try { if (localStorage.getItem('blog.stats.off') === '1') return; } catch { return; }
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
