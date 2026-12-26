(() => {
  const page = document.querySelector('.knowledge-map');
  const byId = id => document.getElementById(id);
  const canvas = byId('map-canvas');
  const input = byId('search-input');
  const list = byId('map-list');
  const more = byId('map-more');
  const back = byId('map-back');
  const reset = byId('map-reset');
  const { topics, notes } = JSON.parse(byId('map-data').textContent);
  const byUrl = new Map(notes.map(note => [note.url, note]));
  const series = new Map();

  // Keep the curated reading order, including notes shared by several topics.
  for (const topic of topics) {
    topic.kind = 'topic';
    topic.notes = topic.members.map(url => byUrl.get(url)).filter(Boolean);
  }
  for (const note of notes) {
    note.kind = 'note';
    note.topics = topics.filter(topic => topic.notes.includes(note));
    note.searchable = [note.title, note.series, note.date, ...note.tags].join(' ').toLowerCase();
    note.url = page.dataset.base + note.url;
    if (!note.series) continue;
    if (!series.has(note.series)) {
      series.set(note.series, { kind: 'series', title: note.series, notes: [] });
    }
    series.get(note.series).notes.push(note);
  }
  for (const group of series.values()) group.notes.sort((a, b) => a.order - b.order);

  const overview = {
    kind: 'overview', title: '全部专题',
    notes: notes.filter(note => note.topics.length > 1)
      .sort((a, b) => b.topics.length - a.topics.length)
  };
  const labels = { topic: '专题', series: '系列', note: '笔记' };
  const trail = [];
  let current = overview;
  let results = [];
  let nodes = [];

  function connectedNotes(note) {
    const peers = series.get(note.series)?.notes || [];
    const adjacent = peers.filter(peer => Math.abs(peer.order - note.order) === 1);
    const related = note.related.map(url => byUrl.get(url)).filter(Boolean);
    return [...new Set([...adjacent, ...related])];
  }

  function neighbors() {
    if (current === overview) return topics;
    if (current.kind === 'note') {
      return [...current.topics, series.get(current.series), ...results].filter(Boolean);
    }
    if (current.kind === 'topic') {
      const groups = [...series.values()].filter(group =>
        group.notes.some(note => current.notes.includes(note)));
      return [...groups, ...results];
    }
    return results;
  }

  function show(target) {
    current = target;
    input.value = target.query || '';
    results = target.kind === 'note' ? connectedNotes(target) : target.notes;
    nodes = neighbors().slice(0, 8);
    const heading = byId('map-title');
    const open = byId('map-open');
    const count = results.length + ' 篇';
    back.hidden = !trail.length;
    reset.hidden = target === overview;
    heading.textContent = target.title;
    open.hidden = !target.url;
    if (target.url) {
      open.href = target.url;
      open.textContent = target.kind === 'note' ? '阅读原文 ↗' : '进入专题 ↗';
    }
    let status = count;
    if (target === overview) {
      heading.textContent = '跨专题笔记';
      status = '选择专题展开';
    } else if (target.kind === 'note') {
      status = '关联笔记 ' + count;
    } else if (target.kind === 'search') {
      status = '找到 ' + count;
    }
    byId('map-status').textContent = status;
    list.replaceChildren();
    addRows();
    draw();
  }

  function explore(target) {
    trail.push(current);
    show(target);
    canvas.focus({ preventScroll: true });
    canvas.scrollIntoView({ block: 'nearest' });
  }

  function addRows() {
    const start = list.children.length;
    for (const note of results.slice(start, start + 6)) {
      const row = document.createElement('li');
      const link = document.createElement('a');
      const meta = document.createElement('small');
      const button = document.createElement('button');
      link.href = note.url;
      link.textContent = note.title;
      meta.textContent = current === overview
        ? note.topics.map(topic => topic.title).join(' · ')
        : [note.date, note.tags[0]].join(' · ');
      link.append(meta);
      button.type = 'button';
      button.textContent = '定位';
      button.setAttribute('aria-label', '在图谱中定位 ' + note.title);
      button.addEventListener('click', () => explore(note));
      row.append(link, button);
      list.append(row);
    }
    more.hidden = list.children.length >= results.length;
    if (start) list.children[start].querySelector('a').focus();
    if (!results.length) {
      const empty = document.createElement('li');
      empty.textContent = current.query ? '请尝试更短的关键词。' : '暂无关联笔记';
      list.append(empty);
    }
  }

  function svg(tag, attributes, text) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text) element.textContent = text;
    return element;
  }

  // Two columns leave enough room for touch targets on narrow screens.
  function position(index, width, height) {
    if (width < 570) {
      const rows = Math.ceil(nodes.length / 2);
      const row = Math.floor(index / 2);
      const above = Math.ceil(rows / 2);
      const slot = row < above ? row - above : row - above + 1;
      const single = index === nodes.length - 1 && index % 2 === 0;
      return { x: width * (single ? 0.5 : index % 2 ? 0.75 : 0.25),
               y: height * (0.5 + slot * 0.19) - 10 };
    }
    const start = nodes.length === 2 ? 0 : -Math.PI / 2;
    const angle = start + index * 2 * Math.PI / nodes.length;
    return { x: width / 2 + (width / 2 - 91) * Math.cos(angle),
             y: height / 2 - 10 + (height / 2 - 62) * Math.sin(angle) };
  }

  function caption(group, text, width, y) {
    const label = svg('text', { y });
    group.append(label);
    const characters = Array.from(text);
    label.textContent = text;
    if (label.getComputedTextLength() <= width) return;
    let low = 0;
    let high = characters.length;
    while (high > low + 1) {
      const middle = Math.floor((low + high) / 2);
      label.textContent = characters.slice(0, middle).join('') + '…';
      if (label.getComputedTextLength() <= width) low = middle;
      else high = middle;
    }
    label.textContent = characters.slice(0, low).join('') + '…';
  }

  function drawNode(node, position, width) {
    const accessible = labels[node.kind] + '，' + node.title;
    const group = svg('g', {
      transform: 'translate(' + position.x + ' ' + position.y + ')',
      class: 'map-node map-' + node.kind, role: 'button', tabindex: 0,
      'aria-label': accessible
    });
    const size = node.kind === 'topic' ? 10 : 7;
    group.append(
      svg('title', {}, accessible),
      svg('rect', { x: -width / 2, y: -22, width, height: 72, fill: 'transparent' }),
      svg('circle', { class: 'map-halo', r: size + 6 }),
      svg('rect', { x: -size, y: -size, width: 2 * size, height: 2 * size,
        rx: node.kind === 'topic' ? size : 2, fill: 'currentColor',
        transform: node.kind === 'series' ? 'rotate(45)' : '' })
    );
    canvas.append(group);
    caption(group, node.title, width - 8, 32);
    group.append(svg('text', { y: 49, class: 'map-detail' },
      node.kind === 'note' ? node.date : node.notes.length + ' 篇'));
    group.addEventListener('click', () => explore(node));
    group.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        explore(node);
      }
    });
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    canvas.replaceChildren();
    const cx = width / 2;
    const cy = height / 2;
    const positions = nodes.map((node, index) => position(index, width, height));
    let shared = false;
    positions.forEach(({ x, y }, index) => {
      canvas.append(svg('line', { x1: cx, y1: cy, x2: x, y2: y }));
      if (current !== overview) return;
      for (let other = 0; other < index; other++) {
        if (!nodes[index].notes.some(note => nodes[other].notes.includes(note))) continue;
        const end = positions[other];
        const bendX = (x + end.x) / 2 - (end.y - y) * 0.13;
        const bendY = (y + end.y) / 2 + (end.x - x) * 0.13;
        const path = ['M', x, y, 'Q', bendX, bendY, end.x, end.y].join(' ');
        canvas.append(svg('path', { d: path, class: 'map-overlap' }));
        shared = true;
      }
    });
    byId('map-hint').textContent = shared ? '虚线连接有共同笔记的专题' : '选择节点查看关联';
    const center = svg('g', { class: 'map-center', transform: 'translate(' + cx + ' ' + cy + ')' });
    center.append(svg('circle', { r: 49 }), svg('circle', { r: 42 }));
    if (current.kind === 'note') {
      const link = svg('a', { href: current.url, 'aria-label': '阅读原文，' + current.title });
      link.append(center);
      canvas.append(link);
    } else {
      canvas.append(center);
    }
    let title = current.title;
    let subtitle = results.length + ' 篇';
    if (current === overview) subtitle = topics.length + ' 个专题';
    if (current.kind === 'note') subtitle = '阅读原文 ↗';
    if (current.query && !results.length) title = '未找到';
    center.append(svg('title', {}, title));
    caption(center, title, 115, -2);
    center.append(svg('text', { y: 19, class: 'map-detail' }, subtitle));
    const nodeWidth = width < 570 ? width / 2 - 8 : 174;
    nodes.forEach((node, i) => drawNode(node, positions[i], nodeWidth));
  }

  function goBack() {
    show(trail.pop() || overview);
    canvas.focus({ preventScroll: true });
  }

  input.addEventListener('input', () => {
    const query = input.value;
    if (!query.trim()) {
      if (current.query) show(trail.pop() || overview);
      return;
    }
    if (!current.query) trail.push(current);
    const terms = query.trim().toLowerCase().split(/\s+/);
    const matches = notes.filter(note => terms.every(term => note.searchable.includes(term)));
    show({ kind: 'search', title: '搜索结果', query, notes: matches });
  });
  page.addEventListener('keydown', event => {
    if (event.key === 'Escape' && trail.length) {
      event.preventDefault();
      goBack();
    }
  });
  reset.addEventListener('click', () => {
    trail.length = 0;
    goBack();
  });
  back.addEventListener('click', goBack);
  more.addEventListener('click', addRows);
  byId('map-fallback').hidden = true;
  page.querySelector('.map-workspace').hidden = false;
  canvas.setAttribute('tabindex', '-1');
  show(overview);
  new ResizeObserver(draw).observe(canvas);
})();
