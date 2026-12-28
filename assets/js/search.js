(() => {
  'use strict';

  const root = document.querySelector('.site-search');
  const form = root.querySelector('form');
  const field = form.elements.q;
  const output = root.querySelector('#search-results');
  const study = root.querySelector('.study-hits');
  const count = root.querySelector('.result-count');
  const recent = root.querySelector('.recent-searches');
  const pages = root.querySelector('nav');
  const ask = root.querySelector('.search-ask');
  const askPath = ask.pathname;
  const retrieval = window.BlogRetrieval;
  const categories = {
    'sci-note': '科研笔记', 'sci-log': '科研日志', learning: '学习笔记',
    reading: '阅读', writing: '写作', life: '生活'
  };
  const filterNames = ['category', 'year', 'tag'];
  const params = new URLSearchParams(location.search);
  const perPage = 10;
  const storageKey = 'blog.search.recent';
  let posts = null;
  let page = Number(params.get('page')) || 1;
  let timer;
  let filtersReady = false;
  let pending;

  function updateAskLink() {
    const query = field.value.trim();
    ask.href = query ? askPath + '?' + new URLSearchParams({ q: query }) : askPath;
  }

  function getRecent() {
    try {
      const values = JSON.parse(localStorage.getItem(storageKey));
      if (Array.isArray(values)) return values.filter(v => typeof v === 'string' && v.length <= field.maxLength).slice(0, 6);
    } catch { /* Private browsing may disable storage. */ }
    return [];
  }

  function showRecent(values) {
    recent.hidden = !values.length;
    const list = recent.querySelector('div');
    list.replaceChildren();
    for (const text of values) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = text;
      button.addEventListener('click', () => {
        field.value = text;
        search();
      });
      list.append(button);
    }
  }

  function saveRecent(clear = false) {
    const text = field.value.trim();
    if (!text && !clear) return;
    const values = clear ? [] : [text, ...getRecent().filter(v => v !== text)].slice(0, 6);
    try {
      if (clear) localStorage.removeItem(storageKey);
      else localStorage.setItem(storageKey, JSON.stringify(values));
    } catch { /* Search still works without persistent storage. */ }
    showRecent(values);
  }

  function buildFilters(catalog) {
    const values = {
      category: catalog.map(p => p.category),
      year: catalog.map(p => p.date.slice(0, 4)),
      tag: catalog.flatMap(p => p.tags || [])
    };
    for (const name of filterNames) {
      const menu = form.elements[name];
      const options = values[name].filter(value => typeof value === 'string' && value);
      const items = [...new Set(options)].sort((a, b) => a.localeCompare(b, 'zh'));
      if (name === 'year') items.reverse();
      for (const key of items) {
        const label = name === 'category' ? categories[key] || key : key;
        menu.add(new Option(label, key));
      }
      if (items.includes(params.get(name))) menu.value = params.get(name);
    }
    filtersReady = true;
  }

  function highlight(node, text, terms) {
    if (!terms.length) {
      node.textContent = text;
      return;
    }
    const pattern = terms.map(t => t.replace(/[.*+?^$(){}|[\]\\]/g, '\\$&')).join('|');
    const regex = new RegExp(pattern, 'gi');
    let cursor = 0;
    for (const hit of text.matchAll(regex)) {
      const mark = document.createElement('mark');
      mark.textContent = hit[0];
      node.append(text.slice(cursor, hit.index), mark);
      cursor = hit.index + hit[0].length;
    }
    node.append(text.slice(cursor));
  }

  function renderPost({ post, section, snippet, url }, terms) {
    const item = document.createElement('article');
    const meta = document.createElement('div');
    meta.className = 'match-meta';
    meta.textContent = [categories[post.category] || post.category, post.date, post.minutes + ' 分钟'].join(' · ');

    const heading = document.createElement('h2');
    const link = document.createElement('a');
    link.href = url;
    highlight(link, post.title, terms);
    heading.append(link);
    item.append(meta, heading);
    if (section && section !== post.title) {
      const anchor = document.createElement('a');
      anchor.className = 'match-section';
      anchor.href = link.href;
      highlight(anchor, '§ ' + section, terms);
      item.append(anchor);
    }
    const excerpt = document.createElement('p');
    highlight(excerpt, snippet, terms);
    item.append(excerpt);
    output.append(item);
  }

  function present(matches, paged = false) {
    root.dispatchEvent(new CustomEvent('search-results', {detail:{matches,paged}}));
  }

  let studyQuery = '';
  async function showStudy(query) {
    if (query && query === studyQuery) return;
    studyQuery = query;
    study.hidden = true;
    study.replaceChildren();
    if (!query) return;
    try {
      const hits = await StudySearch.search(root, query);
      if (!hits.length || query !== studyQuery) return;
      const heading = document.createElement('h2');
      heading.textContent = '知识库与视频';
      const list = document.createElement('div');
      const more = document.createElement('button');
      more.type = 'button';
      more.textContent = '显示更多';
      let offset = 0;
      function append(size) {
        for (const hit of hits.slice(offset, offset + size)) {
          const row = document.createElement('div');
          row.className = 'study-row';
          const title = document.createElement('a');
          title.href = hit.url;
          title.textContent = hit.post.title;
          const meta = document.createElement('small');
          meta.textContent = StudySearch.labels[hit.kind] + ' · ' + hit.section;
          const snippet = document.createElement('p');
          snippet.textContent = hit.snippet;
          row.append(title, meta, snippet, StudySearch.sources(hit));
          list.append(row);
          offset++;
        }
        more.hidden = offset >= hits.length;
      }
      more.addEventListener('click', () => append(5));
      append(2);
      study.replaceChildren(heading, list, more);
      study.hidden = false;
    } catch {
      if (studyQuery !== query) return;
      studyQuery = '';
      study.textContent = '知识库暂时无法加载，仍可搜索文章。';
      study.hidden = false;
    }
  }

  function render() {
    const text = field.value.trim().replace(/\s+/g, ' ');
    const { category, year, tag } = form.elements;
    // Deep links can build the filters directly from the full index.
    const value = name => filtersReady ? form.elements[name].value : params.get(name);
    const filteredBy = filterNames.some(value);
    const withStudy = !value('year') && !value('tag') && (!value('category') || value('category') === 'learning');
    if (!text && !filteredBy) {
      showStudy('');
      if (pending?.kind === 'index') {
        pending.controller.abort();
        pending = null;
      }
      count.textContent = '';
      output.replaceChildren();
      present(null);
      history.replaceState(null, '', location.pathname + location.hash);
      if (!filtersReady) load('catalog');
      return;
    }
    if (!posts) {
      present([]);
      showStudy(withStudy && page === 1 ? text : '');
      load('index');
      return;
    }
    const filtered = posts.filter(post =>
      (!category.value || category.value === post.category)
      && (!year.value || post.date.startsWith(year.value))
      && (!tag.value || post.tags?.includes(tag.value))
    );
    const terms = retrieval.terms(text);
    const hits = retrieval.search(filtered, text, { browse: !text });
    const totalPages = Math.max(1, Math.ceil(hits.length / perPage));
    page = Math.min(totalPages, Math.max(1, Math.trunc(page)));
    showStudy(withStudy && page === 1 ? text : '');
    const start = (page - 1) * perPage;
    count.textContent = hits.length ? '共 ' + hits.length + ' 篇文章' : '没有匹配的博客文章。';
    output.replaceChildren();
    for (const hit of hits.slice(start, start + perPage)) renderPost(hit, terms);

    present(hits.map(hit => hit.post.url), totalPages > 1);
    pages.querySelector('span').textContent = page + ' / ' + totalPages;
    pages.querySelector('[data-step="-1"]').disabled = page === 1;
    pages.querySelector('[data-step="1"]').disabled = page === totalPages;
    const state = new URLSearchParams();
    if (text) state.set('q', text);
    for (const name of filterNames) {
      if (form.elements[name].value) state.set(name, form.elements[name].value);
    }
    if (page > 1) state.set('page', page);
    history.replaceState(null, '', location.pathname + (state.toString() ? '?' + state : '') + location.hash);
  }

  function search() {
    clearTimeout(timer);
    page = 1;
    updateAskLink();
    render();
  }

  field.value = (params.get('q') || '').slice(0, field.maxLength);
  updateAskLink();
  field.addEventListener('input', event => {
    updateAskLink();
    clearTimeout(timer);
    if (event.isComposing) return;
    timer = setTimeout(search, 160);
  });
  form.addEventListener('submit', event => {
    event.preventDefault();
    saveRecent();
    search();
  });
  for (const name of filterNames) form.elements[name].addEventListener('change', search);
  form.addEventListener('reset', event => {
    event.preventDefault();
    for (const name of filterNames) {
      params.delete(name);
      form.elements[name].value = '';
    }
    search();
  });
  recent.querySelector('button').addEventListener('click', () => saveRecent(true));
  study.addEventListener('click', event => {
    if (event.target.closest('a')) saveRecent();
  });
  output.addEventListener('click', event => {
    if (event.target.closest('a')) saveRecent();
  });
  for (const button of pages.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      page += Number(button.dataset.step);
      render();
      count.focus({ preventScroll: true });
      count.scrollIntoView({ block: 'start' });
    });
  }

  async function load(kind) {
    const label = kind === 'index' ? '全文索引' : '筛选选项';
    if (kind === 'index') root.querySelector('.search-summary').hidden = false;
    count.textContent = '正在加载' + label + '…';
    if (pending?.kind === kind) return;
    pending?.controller.abort();
    const controller = new AbortController();
    pending = { kind, controller };
    try {
      const response = await fetch(root.dataset[kind], { signal: controller.signal });
      if (!response.ok) throw new Error('Search index unavailable');
      const rows = await response.json();
      if (controller.signal.aborted) return;
      if (!Array.isArray(rows)) throw new Error('Invalid search data');
      const data = rows.filter(row => row && typeof row.title === 'string'
        && typeof row.url === 'string' && typeof row.date === 'string');
      if (!filtersReady) buildFilters(data);
      if (kind === 'index') posts = data;
    } catch {
      if (controller.signal.aborted) return;
      pending = null;
      root.querySelector('.search-summary').hidden = false;
      count.textContent = label + '加载失败。';
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.textContent = '重试';
      retry.addEventListener('click', render);
      count.append(retry);
      return;
    }
    pending = null;
    render();
  }

  showRecent(getRecent());
  render();
})();
