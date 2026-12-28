(() => {
  'use strict';

  const fold = text => text.normalize('NFKC').toLowerCase().replace(/[\s‐‑–—_·-]+/g, '');
  const time = n => Math.floor(n / 60) + ':' + String(n % 60).padStart(2, '0');
  const labels = {subject:'学科', chapter:'章节', term:'概念', cue:'讲解'};

  // Only strip question words at the ends. Technical names may include 的、计算 or punctuation.
  function keyword(query) {
    return query.trim().replace(/[?？。!！]+$/, '').trim()
      .replace(/^请问[，, ]*/, '')
      .replace(/^(?:请介绍|请解释|如何理解|怎么理解|什么是|何谓|what is\s+(?:the\s+)?)/i, '')
      .replace(/(?:是什么意思|指的是什么|是什么|什么意思|怎么理解|有什么用)$/, '')
      .replace(/的(?:定义|含义|作用)$/, '')
      .trim().replace(/^["“](.+)["”]$/, '$1');
  }

  function build({terms, chapters, subjects}, lessons, base) {
    const graph = (kind, id) => base + '?' + kind + '=' + id;
    const rows = [];
    const byId = new Map();
    function add(kind, id, obj, snippet, scope, note) {
      const row = {
        kind, id, title:obj.title, name:fold(obj.title), snippet, body:fold(snippet),
        aliases: (obj.aliases || '').split(/[,;，；]/).map(fold).filter(Boolean),
        tags: (obj.aliases || '').split(/[\s,;，；]/).map(fold).filter(Boolean),
        examples: fold((obj.examples || []).join(' ')), scope, note,
        graph:graph(kind, id) + '#knowledge'
      };
      rows.push(row);
      byId.set(kind + ':' + id, row);
    }
    for (const [id, s] of Object.entries(subjects)) {
      add('subject', id, s, s.chapters.map(key => chapters[key].title).join('、'), s.title);
    }
    for (const [id, chapter] of Object.entries(chapters)) {
      const passage = lessons.chapters?.[id]?.join('') || chapter.question || '';
      add('chapter', id, chapter, passage, subjects[chapter.subject].title, base + 'notes/' + id + '/');
    }
    for (const [id, term] of Object.entries(terms)) {
      const chapter = chapters[term.chapter];
      add('term', id, term, term.definition, subjects[chapter.subject].title + ' · ' + chapter.title,
        base + 'notes/' + term.chapter + '/?from=' + id + '#' + id);
    }
    for (const [clip, at, heading, body] of lessons.cues || []) {
      const special = lessons.special[clip];
      const [type, id, page] = (special?.[0] || clip).split('-');
      const kind = {t:'term', c:'chapter', s:'subject'}[type];
      const owner = byId.get(kind + ':' + id);
      if (!owner) continue;
      const video = graph(kind, id) + '&group=' + (Number(page) - 1) + '&at=' + at
        + (special ? '&clip=' + encodeURIComponent(clip) : '') + '#knowledge';
      const title = special?.[1] || owner.title;
      const snippet = Array.isArray(body) ? [terms[body[0]]?.definition, body[1]].filter(Boolean).join('\n') : body;
      if (!special && Number(page) === 1 && at === 0) owner.video = {url:video, at};
      rows.push({kind:'cue', id:clip, name:fold(heading), title, heading, body:fold(snippet),
        snippet, scope:owner.scope, note:owner.note, graph:owner.graph, video:{url:video, at}});
    }

    function score(row, q) {
      if (row.kind === 'cue') {
        if (row.name === q) return 5;
        if (row.video.at === 0 && fold(row.title) === q) return 6;
        return row.body.includes(q) ? 9 : row.name.includes(q) ? 10 : 0;
      }
      if (row.name === q) return row.kind === 'term' ? 1 : 2;
      if (row.aliases.includes(q) || row.tags.includes(q)) return 3;
      if (row.name.startsWith(q) || row.aliases.some(alias => alias.includes(q))) return 4;
      if (row.name.includes(q) || row.examples.includes(q)) return 7;
      return row.body.includes(q) ? 8 : 0;
    }

    return query => {
      const literal = fold(query.trim());
      const q = fold(keyword(query)) || literal;
      if (!q) return [];
      const ranked = [];
      for (const row of rows) {
        const rank = row.kind !== 'cue' && row.name === literal ? 1 : score(row, q);
        if (rank) ranked.push({row, rank});
      }
      ranked.sort((a, b) => a.rank - b.rank);
      const seen = new Set();
      const hits = [];
      for (const {row, rank} of ranked) {
        const id = row.video?.url || row.graph;
        if (seen.has(id)) continue;
        seen.add(id);
        const caption = row.kind === 'cue';
        const context = caption && row.heading !== row.title ? ' · ' + row.heading : '';
        const url = caption ? row.video.url : row.note || row.graph;
        hits.push({kind:row.kind, post:{title:row.title + context}, section:row.scope, rank,
          url, graph:row.graph, note:row.note, video:row.video, snippet:row.snippet});
      }
      return hits;
    };
  }

  let cached;
  function fetchJSON(url) {
    return fetch(url, {credentials:'omit'}).then(response => {
      if (!response.ok) throw Error('Study index unavailable');
      return response.json();
    });
  }

  // Captions are optional when offline. The concept index is still useful on its own.
  async function search(root, text) {
    const base = root.dataset.learning;
    cached ||= Promise.all([
      fetchJSON(base + 'concepts.json'), fetchJSON(base + 'lesson-search.json').catch(() => ({}))
    ]).then(([concepts, lessons]) => build(concepts, lessons, base)).catch(error => {
      cached = null;
      throw error;
    });
    return (await cached)(text);
  }

  function sources(hit) {
    const links = document.createElement('span');
    links.className = 'study-links';
    for (const [url, label] of [
      [hit.note, '章节原文'], [hit.graph, '知识图谱'],
      [hit.video?.url, hit.video && '视频 ' + time(hit.video.at)]
    ]) {
      if (!url) continue;
      const a = document.createElement('a');
      a.href = url;
      a.textContent = label;
      links.append(a);
    }
    return links;
  }

  window.StudySearch = {build, search, sources, labels};
})();
