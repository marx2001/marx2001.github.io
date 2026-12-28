(() => {
  const root = document.querySelector('.site-search');
  const graph = document.getElementById('graph');
  const results = document.getElementById('search-results');
  const summary = root.querySelector('.search-summary');
  const toggle = root.querySelector('.search-toggle');
  const pages = root.querySelector('nav');
  let state = { matches:null, paged:false };

  function display() {
    const browsing = state.matches === null;
    const showGraph = browsing || (state.matches.length > 0 && location.hash === '#graph');
    graph.hidden = !showGraph;
    root.classList.toggle('graph-active', showGraph);
    results.hidden = showGraph;
    pages.hidden = showGraph || !state.paged;
    summary.hidden = browsing;
    toggle.hidden = !state.matches?.length;
    toggle.textContent = showGraph ? '查看文章列表' : '用图谱查看';
  }

  root.addEventListener('search-results', event => {
    state = event.detail;
    display();
    graph.dispatchEvent(new CustomEvent('matches', {detail:state.matches}));
  });
  toggle.addEventListener('click', () => {
    history.replaceState(null, '', location.pathname + location.search + (graph.hidden ? '#graph' : '#articles'));
    display();
  });
  window.addEventListener('hashchange', display);
})();
