(() => {
  const key = 'blog.reading.v1';
  const historyLimit = 100;
  const savedLimit = 500;
  const reader = document.getElementById('reader');
  const star = document.querySelector('.reader-save');
  const page = document.querySelector('.reading-list');
  const status = document.querySelector('.reading-status');

  // Only keep local article paths. Stored values are never parsed as HTML.
  function validEntries(items, limit) {
    if (!Array.isArray(items)) return [];
    const paths = new Set();
    return items.filter(item => {
      if (typeof item?.path !== 'string' || typeof item.title !== 'string'
          || !Number.isFinite(item.time) || Math.abs(item.time) > 8.64e15
          || paths.has(item.path) || paths.size >= limit) return false;
      if (!/^\/(?!\/)[^\s\\?#]+$/.test(item.path) || new URL(item.path, location.href).pathname !== item.path) return false;
      paths.add(item.path);
      return true;
    });
  }

  function load() {
    const stored = localStorage.getItem(key);
    let state;
    try { state = JSON.parse(stored); } catch { /* Ignore malformed local data. */ }
    return {
      recording: state?.recording !== false,
      saved: validEntries(state?.saved, savedLimit),
      history: validEntries(state?.history, historyLimit)
    };
  }

  function store(state, removed = []) {
    localStorage.setItem(key, JSON.stringify(state));
    for (const entry of removed) localStorage.removeItem('reading:' + entry.path);
  }

  function withStorage(action) {
    try {
      status.textContent = '';
      action(load());
    } catch {
      status.textContent = '本机阅读数据无法读写，请检查浏览器存储设置。';
      if (reader) reader.dataset.recording = 'false';
    }
  }

  function subscribe(refresh) {
    window.addEventListener('storage', event => {
      if (!event.key || event.key === key) withStorage(refresh);
    });
    window.addEventListener('pageshow', event => {
      if (event.persisted) withStorage(refresh);
    });
  }

  if (star) {
    const path = new URL(star.dataset.path, location.href).pathname;
    const entry = () => ({
      path, title: star.dataset.title, section: star.dataset.section, time: Date.now()
    });

    function refresh(state) {
      const saved = state.saved.some(item => item.path === path);
      star.textContent = saved ? '已收藏' : '收藏';
      star.setAttribute('aria-pressed', String(saved));
      star.hidden = false;
      // An already open tab must not recreate a position cleared on another tab.
      const tracked = state.recording && state.history.some(item => item.path === path);
      reader.dataset.recording = String(tracked);
      if (!tracked) reader.querySelector('.reader-resume').hidden = true;
    }

    withStorage(state => {
      refresh(state);
      if (!state.recording) return;
      state.history = [entry(), ...state.history.filter(item => item.path !== path)];
      store(state, state.history.splice(historyLimit));
      refresh(state);
    });

    star.addEventListener('click', () => withStorage(state => {
      const index = state.saved.findIndex(item => item.path === path);
      if (index >= 0) {
        state.saved.splice(index, 1);
      } else if (state.saved.length < savedLimit) {
        state.saved.unshift(entry());
      } else {
        status.textContent = '已收藏 ' + savedLimit + ' 篇，请先移除部分收藏。';
        return;
      }
      store(state);
      refresh(state);
    }));
    subscribe(refresh);
    return;
  }

  const controls = page.querySelector('.reading-switch');
  const switches = controls.querySelectorAll('button');
  const options = page.querySelector('.history-options');
  const recording = options.querySelector('input');
  const clear = options.querySelector('#clear-history');
  const confirmation = options.querySelector('.clear-confirmation');
  const cancel = options.querySelector('#cancel-clear');
  const confirm = options.querySelector('#confirm-clear');
  const list = page.querySelector('.reading-items');
  const empty = page.querySelector('.reading-empty');
  const dates = new Intl.DateTimeFormat('zh-CN', {dateStyle: 'medium', timeStyle: 'short'});
  let selected = 'saved';

  // Old bookmarks keep their stored date and path but show the current Sci-Note title.
  const noteTitles = new Map(JSON.parse(page.dataset.notes || '[]').map(note => [note.url, note.title]));

  function row(entry) {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = entry.path;
    const title = noteTitles.get(entry.path) || entry.title;
    link.textContent = title;
    const meta = document.createElement('small');
    const action = selected === 'saved' ? '收藏于 ' : '阅读于 ';
    meta.textContent = (entry.section ? entry.section + ' · ' : '') + action + dates.format(entry.time);
    link.append(meta);
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = selected === 'saved' ? '取消收藏' : '移除';
    remove.setAttribute('aria-label', remove.textContent + ' ' + title);
    remove.addEventListener('click', () => withStorage(state => {
      const index = state[selected].findIndex(value => value.path === entry.path);
      if (index >= 0) {
        const removed = state[selected].splice(index, 1);
        store(state, selected === 'history' ? removed : []);
      }
      render(state);
      const next = list.children[index] || list.lastElementChild;
      (next?.querySelector('button') || controls.querySelector('[aria-pressed="true"]')).focus();
    }));
    item.append(link, remove);
    return item;
  }

  function render(state) {
    controls.hidden = false;
    for (const button of switches) {
      const name = button.dataset.list;
      button.setAttribute('aria-pressed', String(selected === name));
      button.querySelector('span').textContent = state[name].length;
    }
    options.hidden = selected !== 'history';
    recording.checked = state.recording;
    confirmation.hidden = true;
    clear.hidden = !state.history.length;
    list.setAttribute('aria-label', selected === 'saved' ? '收藏' : '阅读历史');
    list.replaceChildren(...state[selected].map(row));
    empty.hidden = state[selected].length > 0;
    empty.querySelector('p').textContent = selected === 'saved'
      ? '还没有收藏。在文章开头点击星标，即可在这里找到它。'
      : state.recording ? '暂无阅读历史。' : '已暂停记录阅读历史和续读位置。';
  }

  for (const button of switches) {
    button.addEventListener('click', () => {
      selected = button.dataset.list;
      withStorage(render);
    });
  }
  recording.addEventListener('change', () => withStorage(state => {
    state.recording = recording.checked;
    store(state);
    render(state);
    status.textContent = state.recording ? '已开启阅读记录。' : '已暂停记录阅读历史和续读位置。';
  }));
  clear.addEventListener('click', () => {
    clear.hidden = true;
    confirmation.hidden = false;
    cancel.focus();
  });
  cancel.addEventListener('click', () => {
    confirmation.hidden = true;
    clear.hidden = false;
    clear.focus();
  });
  confirm.addEventListener('click', () => withStorage(state => {
    const removed = state.history.splice(0);
    store(state, removed);
    render(state);
    recording.focus();
    status.textContent = '已清空阅读历史。';
  }));
  withStorage(render);
  subscribe(render);
})();
