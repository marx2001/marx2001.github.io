(() => {
  'use strict';
  const atlas = document.querySelector('.atlas');
  const player = document.querySelector('[data-lesson-player]');
  const preview = player && ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
  // Resolve relative to this script so project Pages and custom domains also work.
  const lessons = new URL('../lessons/', document.currentScript.src);
  const published = group => /^[shqa](?:[0-9]{2})?$/.test(group);
  let request, playingKey = '', dispose = () => {};
  async function selectLesson(key, group, note = false) {
    const target = new URLSearchParams(location.search);
    const identity = [key,target.get('clip'),target.get('at')].join(':');
    if (!player || identity === playingKey) return;
    playingKey = identity;
    request?.abort();
    dispose();
    player.hidden = true;
    player.replaceChildren();
    const bundled = published(group);
    if (!key || (!bundled && !preview) || !/^[a-z0-9-]+$/.test(key)) return;
    const controller = request = new AbortController();
    try {
      const url = bundled ? new URL(group + '.json', lessons) : '/api/lessons/' + key + '.json';
      const response = await fetch(url, {signal: controller.signal});
      if (!response.ok) return;
      const data = await response.json();
      if (controller.signal.aborted) return;
      let clips;
      if (bundled) {
        // Each manifest includes one chapter and its terms, or one subject overview.
        if (!Object.hasOwn(data, key)) return;
        clips = [key, ...data[key].more].map(id => ({...data[id], key: id}));
      } else {
        if (note && data.chapter !== group) return;
        clips = data.clips;
      }
      if (!clips.length) return;
      const toolbar = document.createElement('div');
      toolbar.className = 'film-tools';
      const heading = document.createElement('h2');
      heading.textContent = '视频讲解';
      const picks = document.createElement('select');
      picks.setAttribute('aria-label','切换讲解视频');
      const jump = document.createElement('select');
      jump.setAttribute('aria-label','跳到知识点');
      const stamp = s => Math.floor(s/60) + ':' + String(s%60).padStart(2,'0');
      const label = document.createElement('span');
      label.className = 'film-label';
      const caption = document.createElement('div');
      caption.className = 'film-caption';
      const options = clips.filter(clip => note || clip.key === key || clip.special);
      for (const clip of options) {
        const name = clip.special ? (note || options.filter(c => c.special).length > 1 ? clip.title : '原理动画') :
          (note && clip.key.startsWith('t-') ? clip.title : note ? '章节讲解' : '本页讲解') +
          (clip.pages > 1 ? ' ' + clip.page + '/' + clip.pages : '');
        if (options.length === 1) label.textContent = name;
        picks.add(new Option(name, clip.key));
      }
      toolbar.append(heading, options.length === 1 ? label : picks);
      const slot = document.createElement('div');
      let media, save;
      function pick(initial = false) {
        dispose();
        const clip = options[picks.selectedIndex];
        const key = 'lesson:time:' + clip.key;
        const cues = clip.cues;
        let start = 0;
        try { start = Number(sessionStorage.getItem(key)) || 0; } catch {}
        const instant = initial && target.has('at') ? Number(target.get('at')) : NaN;
        if (Number.isFinite(instant)) start = instant;
        start = Math.max(0, Math.min(start, clip.duration || cues[cues.length-1][0]+900));
        jump.replaceChildren(...cues.map(([s,title]) => new Option(stamp(s) + '　' + title, String(s))));
        function showCue(i) {
          jump.selectedIndex = i;
          caption.textContent = cues[i][2];
        }
        if (clip.frames) {
          media = window.LessonMotion.create(clip, start, showCue);
        } else {
          const video = document.createElement('video');
          video.controls = video.playsInline = true;
          video.preload = 'metadata';
          video.setAttribute('aria-label',clip.title + ' · 视频讲解');
          let previous = -1;
          function sync(t) {
            let i = cues.length - 1;
            while (i > 0 && cues[i][0] > t + .02) i--;
            if (previous !== i) showCue(previous = i);
          }
          sync(start);
          const file = clip.key + '.mp4';
          video.src = (bundled ? new URL(group + '/' + file, lessons).href : '/api/lessons/' + file) + '#t=' + (start || .01);
          video.ontimeupdate = () => sync(video.currentTime);
          video.onloadedmetadata = () => {
            if (start) video.currentTime = Math.min(start,video.duration);
          };
          video.onerror = () => { caption.textContent = '视频暂时无法播放。'; };
          media = {element:video,play:() => video.play().catch(() => {}),
            seek(t) { start = t; video.currentTime = t; sync(t); },
            time:() => video.ended ? 0 : video.currentTime,
            destroy() {
              video.ontimeupdate = video.onloadedmetadata = video.onerror = null;
              video.pause();
              video.removeAttribute('src');
              video.load();
            }};
        }
        slot.replaceChildren(media.element);
        save = () => {
          const time = media.time();
          try { sessionStorage.setItem(key, String(time >= clip.duration ? 0 : time)); } catch {}
        };
        window.addEventListener('pagehide',save);
        dispose = () => {
          save();
          window.removeEventListener('pagehide',save);
          media.destroy();
          dispose = () => {};
        };
      }
      picks.onchange = () => pick();
      jump.onchange = () => { media.seek(Number(jump.value)); media.play(); };
      player.append(toolbar, slot, jump, caption);
      const requested = target.get('clip');
      if (options.some(c => c.key === requested)) picks.value = requested;
      else if (options.some(c => c.key === key)) picks.value = key;
      pick(true);
      player.hidden = false;
    } catch { /* Text and diagrams remain usable when a lesson is unavailable. */ }
  }
  if (player && atlas) {
    const narrow = matchMedia('(max-width: 991px)');
    const sidebar = player.parentNode;
    const position = () => {
      if (narrow.matches) atlas.querySelector('.atlas-stage').before(player);
      else sidebar.prepend(player);
    };
    narrow.addEventListener('change',position);
    position();
  }
  if (!atlas) {
    const target = new URLSearchParams(location.search).get('from');
    const current = Array.from(document.querySelectorAll('.lesson-toc a')).find(a => a.hash === '#' + target);
    const shortcut = document.querySelector('.lesson-selected');
    const group = Math.max(0, parseInt(new URLSearchParams(location.search).get('group'),10) || 0);
    const chapter = player?.dataset.lessonPlayer;
    const selected = current && target !== 'thread';
    if (chapter) selectLesson((selected ? 't-' + target : 'c-' + chapter) + '-' + (group + 1), chapter, true);
    if (chapter && group && !selected) {
      const back = document.querySelector('.lesson-return');
      const url = new URL(back.href);
      url.searchParams.set('group',group);
      back.href = url;
    }
    if (selected && shortcut) {
      current.setAttribute('aria-current', 'location');
      shortcut.href = current.hash;
      shortcut.textContent = current.textContent + ' ↓';
      shortcut.hidden = false;
      const back = document.querySelector('.lesson-return');
      const url = new URL(back.href);
      url.search = new URLSearchParams({term:target, ...(group ? {group} : {})});
      back.href = url;
      back.textContent = '返回概念图谱 →';
    }
    return;
  }
  const index = new URL(atlas.dataset.index, location.href);
  const learning = new URL('.', index);
  const base = learning.pathname.replace(/\/learning\/$/, '');
  const el = (tag, text, style) => {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (style) item.className = style;
    return item;
  };
  function link(label, url) {
    const a = el('a', label);
    a.href = url;
    return a;
  }
  function button(label, action, style) {
    const item = el('button', label, style);
    item.type = 'button';
    item.addEventListener('click', action);
    return item;
  }
  function toPage(state, url = learning) {
    const result = new URL(url);
    result.search = new URLSearchParams(Object.entries(state).filter(([,v]) => v));
    result.hash = 'knowledge';
    return result;
  }
  const normalize = text => text.normalize('NFKC').toLowerCase().replace(/[\s‐‑–—_·-]+/g, '');
  const names = { subject: '学科', chapter: '章节', term: '概念' };
  let loading;
  function load() {
    if (!loading) loading = fetch(index).then(response => {
      if (!response.ok) throw Error('knowledge index');
      return response.json();
    }).then(data => {
      const catalog = [];
      const add = (kind, entries) => Object.entries(entries).forEach(([id, obj]) => {
        const subject = kind === 'subject' ? id : obj.subject || data.chapters[obj.chapter].subject;
        const alias = [obj.aliases, ...(obj.examples || [])].filter(Boolean).join(' ');
        catalog.push({kind, id, title: obj.title, subject,
          key: normalize(obj.title), aliases: normalize(alias), description: normalize(obj.definition || data.subjects[subject].title)});
      });
      add('subject', data.subjects);
      add('chapter', data.chapters);
      add('term', data.terms);
      function match(query) {
        const q = normalize(query);
        if (!q) return [];
        const score = n => n.key === q ? 0 : n.key.startsWith(q) ? 1 : n.key.includes(q) ? 2 :
          n.aliases.includes(q) ? 3 : n.description.includes(q) ? 4 : 5;
        return catalog.filter(n => score(n) < 5).sort((a,b) => score(a) - score(b));
      }
      return {...data, match};
    }).catch(error => { loading = null; throw error; });
    return loading;
  }

  const $ = selector => atlas.querySelector(selector);
  const field = $('.atlas-field');
  const bar = $('.atlas-path');
  const mode = $('.atlas-mode');
  const info = $('.atlas-meaning');
  const list = $('.atlas-list');
  const status = $('.atlas-status');
  const pager = $('.atlas-pager');
  const query = $('#knowledge-query');
  const back = $('.atlas-back');
  const size = 9;
  const params = () => Object.fromEntries(new URLSearchParams(location.search));
  const own = (dict, key) => Object.prototype.hasOwnProperty.call(dict, key);

  function start({redirects, subjects, terms, chapters, match}) {
    let state, parent, items, center, count, page, directory = false;
    function open(next, replace = false) {
      const depth = (history.state?.atlasDepth || 0) + (replace ? 0 : 1);
      history[replace ? 'replaceState' : 'pushState']({atlasDepth: depth}, '', toPage(next, location.href));
      show();
      if (document.activeElement === query) return;
      if (atlas.getBoundingClientRect().top < -5) atlas.scrollIntoView({block: 'start'});
      (directory ? mode : field).focus({preventScroll:true});
    }
    function goBack() {
      if (history.state?.atlasDepth) history.back();
      else if (parent) open(parent, true);
    }
    function crumb(label, target) {
      if (bar.childNodes.length) bar.append(el('span','/'));
      bar.append(target ? button(label, () => open(target)) : el('strong', label));
    }
    function item(kind, id) {
      const entry = ({subject:subjects, chapter:chapters, term:terms})[kind][id];
      const detail = kind === 'subject' ? entry.chapters.length + ' 章' : kind === 'chapter' ? entry.terms.length + ' 个概念' :
        state.term || state.q ? subjects[chapters[entry.chapter].subject].title : '';
      return {kind, title:entry.title, detail, target:{[kind]:id}};
    }
    function show() {
      const p = params();
      const q = (p.q || '').trim().slice(0, 180);
      const term = !q && own(terms,p.term) ? p.term : '';
      const chapter = term ? terms[term].chapter : !q && own(chapters,p.chapter) ? p.chapter : '';
      const requested = p.subject || (own(redirects, p.book) ? redirects[p.book] : p.book);
      const subject = chapter ? chapters[chapter].subject : !q && own(subjects,requested) ? requested : '';
      state = {q, subject, chapter, term};
      if (query.value.trim() !== q) query.value = q;
      bar.replaceChildren();
      info.replaceChildren();
      info.hidden = !chapter;
      const group = Math.max(0, Math.floor(Number(p.group)||0));
      const pageQuery = group && !directory ? 'group=' + group : '';
      parent = null;
      crumb('全部学科', q || subject ? {} : null);
      if (subject) crumb(subjects[subject].title, chapter ? {subject} : null);
      if (chapter) {
        const note = chapters[chapter];
        crumb(note.title, term ? {chapter} : null);
        const url = base + note.url;
        if (term) {
          const title = el('div', '', 'atlas-definition');
          title.append(el('h3', terms[term].title), link('概念脉络 →', url + '?from=' + term + (pageQuery ? '&' + pageQuery : '') + (published(chapter) || preview ? '#reader' : note.question ? '#thread' : '#' + term)));
          info.append(title, el('p', terms[term].definition));
          const entry = terms[term];
          if (entry.examples?.length) {
            info.append(link('公式与例子 · ' + entry.examples.join('、'), url + '?from=' + term + (pageQuery ? '&' + pageQuery : '') + '#' + term));
          }
        } else {
          if (note.question) info.append(el('p', note.question));
          info.append(link('本章脉络 →',url + (pageQuery ? '?' + pageQuery : '')));
        }
      }
      if (q) {
        crumb('搜索结果');
        parent = {};
        items = match(q).map(n => item(n.kind,n.id));
        center = items.length ? '搜索结果' : '未找到';
        count = items.length + ' 项';
      } else if (term) {
        parent = {chapter};
        const edges = terms[term].related;
        items = edges.map(id => {
          const node = item('term',id);
          if (terms[id].parent === term) node.detail = '延伸概念';
          if (terms[term].parent === id) node.detail = '上层概念';
          return node;
        });
        center = terms[term].title;
        count = items.length + ' 个关联词';
      } else if (chapter) {
        parent = {subject};
        center = chapters[chapter].title;
        const ch = chapters[chapter];
        const ordered = directory ? ch.terms : [...new Set([...(ch.path || []), ...ch.terms])];
        items = ordered.map(id => {
          const node = item('term',id);
          if (terms[id].parent) node.detail = terms[terms[id].parent].title;
          return node;
        });
        count = items.length + ' 个概念';
      } else if (subject) {
        parent = {};
        center = subjects[subject].title;
        const order = subjects[subject].chapters.slice();
        // Surface core chapters first. Directory view keeps the reading order.
        if (!directory) order.sort((a,b) => Number(!!chapters[b].featured) - Number(!!chapters[a].featured));
        items = order.map(id => item('chapter',id));
        count = items.length + ' 章';
      } else {
        center = '知识库';
        items = Object.keys(subjects).map(id => item('subject',id));
        count = items.length + ' 门学科';
      }
      page = Math.min(Math.max(0, Math.floor(Number(p.group)||0)), Math.max(0, Math.ceil(items.length / size)-1));
      const clipId = term ? 't-' + term : chapter ? 'c-' + chapter : subject ? 's-' + subject : '';
      selectLesson(clipId && !directory ? clipId + '-' + (page + 1) : '', chapter || subject);
      back.hidden = !parent;
      $('.atlas-guide span').textContent = q ? '搜索学科、章节和概念' : term ? '关联概念' :
        chapter ? '选择概念查看释义' : subject ? '选择章节' : '选择学科';
      mode.textContent = directory ? '图谱' : '目录';
      mode.setAttribute('aria-pressed',String(directory));
      $('.atlas-stage').hidden = directory;
      list.hidden = !directory;
      status.textContent = items.length ? '' : '没有匹配的内容，请换一个关键词。';
      if (directory) {
        list.replaceChildren(...items.map(n => {
          const line = button(n.title, () => open(n.target));
          line.append(el('small', n.detail || names[n.kind]));
          return line;
        }));
      } else draw();
    }

    function draw() {
      const width = field.clientWidth;
      if (!width || directory || !items) return;
      const nodes = items.slice(page*size,(page+1)*size);
      const total = Math.ceil(items.length/size);
      pager.hidden = total <= 1;
      pager.querySelector('span').textContent = (page+1) + ' / ' + total;
      pager.querySelectorAll('button').forEach(b => {
        const next = page + Number(b.dataset.page);
        b.disabled = next < 0 || next >= total;
      });
      const compact = width < 580;
      const height = compact ? 135 + Math.ceil(nodes.length/2)*104 : 490;
      const cx = width/2, cy = compact ? 64 : height/2-7;
      field.style.height = height+'px';
      const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
      svg.setAttribute('aria-hidden','true');
      const core = el('div', '', 'atlas-center');
      core.style.top = cy+'px';
      if (Array.from(center).length > 12) core.classList.add('atlas-long');
      core.append(el('strong',center),el('small',count));
      field.replaceChildren(svg,core);
      nodes.forEach((n,i) => {
        const angle = 2*Math.PI*i/nodes.length - Math.PI/2;
        const lastOdd = i === nodes.length-1 && i%2 === 0;
        const x = compact ? (lastOdd ? cx : width * (i%2 ? .754 : .246)) : cx + (cx - 91)*Math.cos(angle);
        const y = compact ? 151 + Math.floor(i/2)*104 : cy - 11 + 183*Math.sin(angle);
        const line = document.createElementNS(svg.namespaceURI,'path');
        const bend = Math.min(24, Math.abs(x-cx)/2);
        const route = compact && x !== cx
          ? ['M',cx,cy,'V',y-bend,'Q',cx,y,cx+Math.sign(x-cx)*bend,y,'H',x]
          : ['M',cx,cy,'L',x,y];
        line.setAttribute('d',route.join(' '));
        svg.append(line);
        const node = button('', () => open(n.target),'atlas-node atlas-'+n.kind);
        node.style.left = x+'px';
        node.style.top = y+'px';
        node.style.width = (compact ? width*.48 : Math.min(179, width*.225))+'px';
        node.setAttribute('aria-label', names[n.kind]+'，'+n.title);
        node.append(el('i'),el('span',n.title));
        if (n.detail) node.append(el('small',n.detail));
        field.append(node);
      });
    }
    back.addEventListener('click',goBack);
    atlas.addEventListener('keydown', event => {
      if (event.key === 'Escape' && parent) {
        event.preventDefault();
        goBack();
      }
    });
    mode.addEventListener('click', () => { directory = !directory; show(); });
    pager.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      open({...state, group:page+Number(b.dataset.page)}, true);
    }));
    function search() {
      const q = query.value.trim();
      if (!q && state.q && history.state?.atlasDepth) goBack();
      else if (q !== state.q) open({q}, !!state.q);
    }
    query.addEventListener('input', e => { if (!e.isComposing) search(); });
    query.addEventListener('compositionend', search);
    window.addEventListener('popstate', show);
    $('.atlas-fallback').hidden = true;
    $('.atlas-runtime').hidden = false;
    show();
    let width = field.clientWidth;
    new ResizeObserver(() => {
      if (width !== field.clientWidth) { width = field.clientWidth; draw(); }
    }).observe(field);
  }
  load().then(start).catch(() => {
    $('.atlas-fallback').hidden = false;
    $('.atlas-runtime').hidden = true;
    query.hidden = true;
    status.textContent = '图谱暂时无法加载，可以直接打开章节笔记。';
  });
})();
