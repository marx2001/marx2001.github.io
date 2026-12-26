(() => {
  'use strict';

  // Keep offsets in UTF-16 units so they agree with the heading offsets in search.json.
  const digits = '₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹';
  const fold = text => text.toLowerCase().replace(/i\u0307/g, 'i')
    .replace(/[₀-₉⁰¹²³⁴-⁹]/g, c => digits.indexOf(c) % 10)
    .replace(/[−–—]/g, '-');
  const aliases = new Map();
  for (const group of [
    ['第一性原理', 'first principles', 'first-principles', 'ab initio'],
    ['密度泛函理论', 'density functional theory', 'dft'],
    ['能带', 'band structure', 'electronic bands'],
    ['态密度', 'density of states', 'dos'],
    ['投影态密度', 'projected density of states', 'pdos'],
    ['自旋轨道耦合', '自旋-轨道耦合', 'spin-orbit coupling', 'spin orbit coupling', 'soc'],
    ['磁各向异性', '磁晶各向异性', 'magnetic anisotropy', 'mae'],
    ['dmi', 'dzyaloshinskii-moriya', 'dzyaloshinskii--moriya', '反对称交换', '反对称磁交换'],
    ['四态法', '四态能量映射法', 'four-state', 'four state'],
    ['斯格明子', 'skyrmion'], ['铁电', 'ferroelectric'], ['铁磁', 'ferromagnetic'],
    ['紧束缚', 'tight binding', 'tight-binding'], ['哈密顿量', '哈密顿算符', 'hamiltonian'],
    ['拓扑绝缘体', 'topological insulator'], ['边缘态', 'edge state'],
    ['贝里曲率', '贝利曲率', 'berry曲率', 'berry curvature'], ['陈数', 'chern number', 'chern数'],
    ['交错磁', 'altermagnet'], ['布里渊区', 'brillouin zone'], ['能隙', '带隙', 'band gap'],
    ['机器学习', 'machine learning', 'ml'], ['量子力学', 'quantum mechanics'],
    ['角动量', 'angular momentum'], ['对称性', 'symmetry'], ['守恒律', 'conservation law'],
    ['不确定性原理', '测不准原理', 'uncertainty principle'], ['薛定谔', 'schrödinger', 'schrodinger'],
    ['线性代数', 'linear algebra'], ['特征值', 'eigenvalue'], ['特征向量', 'eigenvector'],
    ['脚本', '代码', 'script', 'code'], ['能带拟合', 'band fitting'],
    ['ℏ', '\\hbar'], ['ψ', '\\psi'], ['σ', '\\sigma'], ['λ', '\\lambda'], ['π', '\\pi']
  ]) {
    for (const term of group) aliases.set(term, group);
  }
  const multiword = [...aliases.keys()].filter(key => key.includes(' ')).sort((a, b) => b.length - a.length);
  // Filtering creates new arrays but reuses the original post objects.
  const indexes = new WeakMap();

  function index(post) {
    if (indexes.has(post)) return indexes.get(post);
    const text = fold(post.content || '');
    const headings = post.sections || [];
    const sections = [];
    if (!headings.length || headings[0].start > 0) {
      sections.push({ start: 0, id: '', title: '' });
    }
    sections.push(...headings);
    const topics = Array.isArray(post.topics) ? post.topics : [post.topics];
    const entry = {
      title: fold(post.title || ''),
      labels: fold([post.date, ...(post.tags || []), ...topics, post.summary].join(' ')),
      parts: sections.map((section, i) => ({
        section,
        heading: fold(section.title),
        text: text.slice(section.start, sections[i + 1]?.start)
      }))
    };
    indexes.set(post, entry);
    return entry;
  }

  function variants(word) {
    const forms = new Set([word, ...(aliases.get(word) || [])]);
    if (/^[a-z_][\w.]*\(\)$/.test(word)) forms.add(word.slice(0, -1));
    // TeX subscripts and superscripts may use braces or a styling command.
    const formula = word.match(/^([a-z]|\\[a-z]+)([_^])\{?([a-z0-9+-]+)\}?$/);
    if (formula) {
      const [, base, operator, value] = formula;
      for (const name of aliases.get(base) || [base]) {
        forms.add(name + operator + value);
        forms.add(name + operator + '{' + value + '}');
        forms.add(name + '}' + operator + '{' + value + '}');
      }
    }
    return [...forms];
  }

  function parse(query, question) {
    const raw = fold(query.trim().replace(/\s+/g, ' ').replace(/[“”]/g, '"'));
    const groups = [];
    const quoted = new Set();
    for (const token of raw.matchAll(/"([^"]+)"|([^"]+)/g)) {
      if (token[1]) {
        const literal = token[1].trim();
        if (literal) {
          quoted.add(literal);
          groups.push([literal]);
        }
        continue;
      }
      let text = token[2];
      if (question) {
        // Keep unfamiliar nouns intact. Short overlapping Han n-grams produce spurious answers.
        text = text.replace(/我想知道|请问|请介绍|如何使用|如何用|如何|怎么使用|怎么用|怎么样|怎样|怎么|为什么|为何|是什么|什么是|什么|有哪些|哪些|哪里|需要|里的|中的|的|使用|(?<!量子)计算|进行|[？?，。！；、：]/g, ' ')
          .replace(/\b(?:a|an|the|how|can|do|i|to|what|are|is|in|for|of|using|use|with|calculate|why)\b/g, ' ');
      }
      if (aliases.has(text.trim())) {
        groups.push(variants(text.trim()));
        continue;
      }
      text = text.replace(/([\u3400-\u9fff])([a-z0-9])/g, '$1 $2')
        .replace(/([a-z0-9])([\u3400-\u9fff])/g, '$1 $2').trim();
      while (text) {
        const phrase = multiword.find(term => text === term || text.startsWith(term + ' '));
        const word = phrase || text.split(' ', 1)[0];
        if (!groups.some(group => group.includes(word))) groups.push(variants(word));
        text = text.slice(word.length).trimStart();
      }
    }
    return { phrase: raw.replace(/"/g, ''), groups, quoted };
  }

  // Literal scans avoid interpreting metacharacters in formulas, filenames and code.
  function locate(text, forms) {
    for (const term of forms) {
      let at = text.indexOf(term);
      if (/^[a-z]{2,3}$/.test(term)) {
        while (at !== -1 && (/[a-z]/.test(text.charAt(at - 1)) || /[a-z]/.test(text.charAt(at + term.length)))) {
          at = text.indexOf(term, at + term.length);
        }
      }
      if (at !== -1) return at;
    }
    return -1;
  }

  function rank(post, plan) {
    const { title, labels, parts } = index(post);
    const { phrase, groups, quoted } = plan;
    const found = groups.map(forms => locate(title, forms) >= 0);
    const titleHits = found.filter(Boolean).length;
    const titleScore = title === phrase ? 60 : title.includes(phrase) ? 30 : 0;
    let score = titleScore + titleHits * 12;
    let best = { part: parts[0], offset: 0, score: 0 };
    for (const part of parts) {
      const direct = part.text.indexOf(phrase);
      const offsets = [];
      let headingHits = 0;
      let quotedAt = -1;
      for (const [i, forms] of groups.entries()) {
        const at = locate(part.text, forms);
        if (at < 0) continue;
        found[i] = true;
        offsets.push(at);
        if (quoted.has(forms[0])) quotedAt = at;
        if (locate(part.heading, forms) >= 0) headingHits++;
      }
      if (!offsets.length) continue;
      const close = offsets.length > 1 && Math.max(...offsets) - Math.min(...offsets) < 160;
      const relevance = offsets.length * 8 + headingHits * 4 + (direct >= 0 ? 4 : 0)
        + (close ? 5 : 0) + (quotedAt >= 0 ? 6 : 0);
      if (relevance > best.score) {
        const offset = [direct, quotedAt, Math.min(...offsets)].find(at => at >= 0);
        best = { part, offset, score: relevance };
      }
    }
    if (!groups.every((forms, i) => found[i] || locate(labels, forms) >= 0)) return null;
    if (titleHits === groups.length) score += 8 / (1 + title.length / 10);
    return { post, part: best.part, offset: best.offset, score: score + best.score + 1 };
  }

  function result(hit, length) {
    const { post, part, offset, score } = hit;
    const { section } = part;
    const body = post.content || '';
    const start = section.start + Math.max(0, offset - Math.floor(length / 4));
    const end = Math.min(section.start + part.text.length, start + length);
    const snippet = (start > section.start ? '…' : '') + body.slice(start, end).trim()
      + (end < section.start + part.text.length ? '…' : '');
    const url = post.url + (section.id ? '#' + encodeURIComponent(section.id) : '');
    return { post, score, snippet, url, section: section.title };
  }

  function search(posts, query, { limit = Infinity, question = false, browse = false } = {}) {
    const plan = parse(query, question || /[?？]$/.test(query.trim()));
    if (!plan.groups.length && (!browse || query.trim())) return [];
    const ranked = [];
    for (const post of posts) {
      if (!/^\/(?!\/)/.test(post.url) || /[\\\u0000-\u001f]/.test(post.url)) continue;
      if (!query.trim()) {
        ranked.push({ post, score: 0, offset: 0, part: { section: { start: 0, title: '' }, text: post.content || '' } });
        continue;
      }
      const hit = rank(post, plan);
      if (hit) ranked.push(hit);
    }
    ranked.sort((a, b) => b.score - a.score);
    const length = Math.max(question ? 350 : 160, plan.phrase.length + 60);
    const hits = [];
    for (const hit of ranked) {
      if (hits.length >= limit) break;
      const answer = result(hit, length);
      // An answer needs a passage supporting its terms. A full-text search may
      // still show posts where the words only occur in unrelated chapters.
      if (question) {
        const evidence = fold([hit.post.title, answer.section, answer.snippet].join(' '));
        if (!plan.groups.every(forms => locate(evidence, forms) >= 0)) continue;
      }
      hits.push(answer);
    }
    return hits;
  }

  function terms(query) {
    return parse(query, /[?？]$/.test(query.trim())).groups.flat().sort((a, b) => b.length - a.length);
  }

  window.BlogRetrieval = { search, terms };
})();
