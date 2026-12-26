(() => {
  'use strict';

  const root = document.querySelector('.blog-archive');
  const year = root.querySelector('[name=year]');
  const month = root.querySelector('[name=month]');
  const category = root.querySelector('[name=category]');
  const calendar = root.querySelector('.year-calendar');
  const filters = root.querySelector('.month-filters');
  const reset = filters.querySelector('button');
  const count = root.querySelector('.archive-count');
  const groups = root.querySelectorAll('.archive-month');
  const records = Array.from(root.querySelectorAll('.archive-month a'), link => ({
    link,
    date: link.querySelector('time').dateTime,
    category: link.dataset.category,
    tags: JSON.parse(link.dataset.tags).filter(tag => tag !== link.querySelector('small').textContent)
  }));
  if (!records.length) return;

  const params = new URLSearchParams(location.search);
  const pad = value => String(value).padStart(2, '0');
  const years = [...new Set(records.map(item => item.date.slice(0, 4)))].sort().reverse();
  for (const value of years) year.add(new Option(value + ' 年', value));
  let day = params.get('date') || '';
  if (!records.some(item => item.date === day)) day = '';
  const requested = day.slice(0, 4) || params.get('year');
  if (years.includes(requested)) year.value = requested;
  month.value = day.slice(5, 7) || pad(params.get('month') || '');
  category.value = params.get('category') || '';
  if (!month.value) month.selectedIndex = 0;
  if (!category.value) category.selectedIndex = 0;

  function showTopics(articles) {
    const topics = root.querySelector('.year-topics');
    const list = topics.querySelector('div');
    const totals = new Map();
    for (const item of articles) {
      for (const tag of item.tags) totals.set(tag, (totals.get(tag) || 0) + 1);
    }
    topics.hidden = !totals.size;
    list.replaceChildren();
    for (const [tag, n] of [...totals].sort((a, b) => b[1] - a[1])) {
      const link = document.createElement('a');
      link.href = root.dataset.search + '?' + new URLSearchParams({ year: year.value, tag });
      link.textContent = tag + ' · ' + n;
      list.append(link);
    }
  }

  function showYear() {
    const articles = records.filter(item => item.date.startsWith(year.value));
    const days = new Map();
    for (const item of articles) {
      if (!days.has(item.date)) days.set(item.date, { total: 0, logs: 0 });
      const counts = days.get(item.date);
      counts.total++;
      if (item.category === 'sci-log') counts.logs++;
    }
    const logCount = articles.filter(item => item.category === 'sci-log').length;
    root.querySelector('.year-summary').textContent = articles.length + ' 篇文章 · ' + logCount + ' 篇科研日志';
    showTopics(articles);
    calendar.replaceChildren();

    // Three equal periods stay legible when stacked on narrow screens. Use calendar
    // dates in UTC, independent of the visitor's time zone and daylight saving.
    for (const first of [1, 5, 9]) {
      const period = document.createElement('div');
      const labels = document.createElement('div');
      labels.className = 'month-labels';
      const grid = document.createElement('div');
      grid.className = 'day-grid';
      const weekday = new Date(Date.UTC(year.value, first - 1, 1)).getUTCDay();
      const offset = (weekday + 6) % 7;
      for (let i = 0; i < offset; i++) grid.append(document.createElement('i'));
      for (let m = first; m < first + 4; m++) {
        const label = document.createElement('button');
        label.type = 'button';
        label.textContent = m + ' 月';
        label.dataset.month = pad(m);
        labels.append(label);

        const length = new Date(Date.UTC(year.value, m, 0)).getUTCDate();
        for (let d = 1; d <= length; d++) {
          const date = [year.value, pad(m), pad(d)].join('-');
          const entry = days.get(date);
          const cell = document.createElement(entry ? 'button' : 'span');
          if (entry) {
            cell.type = 'button';
            cell.dataset.date = date;
            cell.className = entry.logs ? 'with-log' : 'with-post';
            cell.title = date + ' · ' + entry.total + ' 篇文章' + (entry.logs ? '，含科研日志' : '');
            cell.setAttribute('aria-label', cell.title);
          }
          grid.append(cell);
        }
      }
      period.append(labels, grid);
      calendar.append(period);
    }
  }

  function filter() {
    let matches = 0;
    for (const record of records) {
      const inPeriod = day ? record.date === day : record.date.startsWith(year.value + '-' + month.value);
      record.link.hidden = !inPeriod || (category.value && category.value !== record.category);
      if (!record.link.hidden) matches++;
    }
    for (const group of groups) {
      const visible = group.querySelectorAll('a:not([hidden])').length;
      group.hidden = visible === 0;
      group.open = visible > 0;
      group.querySelector('summary span').textContent = visible + ' 篇';
    }
    for (const cell of calendar.querySelectorAll('button')) {
      const selected = day ? cell.dataset.date === day : cell.dataset.month === month.value;
      cell.setAttribute('aria-pressed', String(selected));
    }
    reset.hidden = !month.value && !category.value;
    count.textContent = (day ? day + ' · ' : '') + (matches ? '共 ' + matches + ' 篇文章' : '这一时段没有符合条件的文章。');
    const query = new URLSearchParams({ year: year.value });
    if (month.value) query.set('month', month.value);
    if (category.value) query.set('category', category.value);
    if (day) query.set('date', day);
    history.replaceState(null, '', location.pathname + '?' + query);
  }

  function resetFilters() {
    day = '';
    month.value = '';
    category.value = '';
    filter();
  }

  year.addEventListener('change', () => {
    showYear();
    resetFilters();
  });
  month.addEventListener('change', () => {
    day = '';
    filter();
  });
  category.addEventListener('change', filter);
  reset.addEventListener('click', resetFilters);
  calendar.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    day = button.dataset.date || '';
    month.value = button.dataset.month || day.slice(5, 7);
    category.value = '';
    filter();
    count.focus({ preventScroll: true });
    filters.scrollIntoView({ block: 'start' });
  });

  showYear();
  filter();
  root.querySelector('.archive-year').hidden = false;
  filters.hidden = false;
})();
