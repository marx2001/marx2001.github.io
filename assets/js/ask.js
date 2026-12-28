const main = document.querySelector('.notebook-ask');
const el = selector => main.querySelector(selector);
const input = el('input');
const model = el('.model-button');
const progress = el('.model-status');
const output = el('.ask-output');
const generated = el('.generated');
const status = el('.ask-status');
const link = el('.ask-links a');
const searchURL = link.href;
let index, worker, ready = false, busy = false, version = 0, current;

function element(tag, text) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  return node;
}
function source(hit, label) {
  const a = element('a', label);
  a.href = hit.url;
  a.title = hit.post.title;
  return a;
}

// Rank complete sentences by query coverage, passage rank, and shared terms.
// Keep the original wording and link to the heading the passage came from.
function extract(hits, query) {
  const terms = BlogRetrieval.terms(query);
  const candidates = [];
  hits.forEach((hit, i) => {
    let snippet = hit.snippet.replace(/[\u200b\uFEFF]/g, '').trim();
    for (const title of [hit.section, hit.post.title, 'Recording']) {
      if (title && snippet.startsWith(title)) snippet = snippet.slice(title.length).trim();
    }
    const sentences = snippet.split(/(?<=[。！？])|\.\s+(?=[A-Z])/u);
    sentences.forEach((text, j) => {
      text = text.trim();
      if (text.length < 12 || text.length > 225 || /…$|^…|(?:[^=]*=){4}/.test(text)) return;
      const lower = text.toLowerCase();
      const matches = terms.filter(t => lower.includes(t));
      if (!matches.length && j !== 0) return;
      const score = matches.length * 2 + 4 / (i + 1) + 1 / (j + 1);
      candidates.push({text, i, matches, score});
    });
  });
  for (const c of candidates) {
    const support = candidates.filter(other => c.i !== other.i && other.matches.some(t => c.matches.includes(t)));
    c.score += Math.min(1, support.length / 4);
  }
  const chosen = [];
  for (const c of candidates.sort((a,b) => b.score - a.score)) {
    if (chosen.some(x => x.i === c.i || x.text === c.text)) continue;
    if (chosen.length && (!c.matches.length || c.score < chosen[0].score * .62)) break;
    chosen.push(c);
    if (chosen.length === 2) break;
  }
  return chosen;
}

function generate() {
  if (!ready || !current || busy) return;
  busy = true;
  progress.textContent = '本机正在整理答案…';
  const {query, hits, id} = current;
  const passages = hits.slice(0, 3).map((h, i) => '[' + (i+1) + '] ' + h.post.title + ' ' + h.snippet);
  worker.postMessage({type:'ask', query, passages, id});
}
function disable(message) {
  if (worker) worker.terminate();
  worker = null;
  ready = busy = false;
  model.disabled = false;
  model.textContent = '加载 Qwen2.5 0.5B';
  progress.textContent = message;
  generated.hidden = true;
}
model.addEventListener('click', async () => {
  if (worker) return disable('已停止本机 AI。');
  model.disabled = true;
  progress.textContent = '正在检查设备…';
  try {
    if (!navigator.gpu || !await navigator.gpu.requestAdapter()) {
      return disable('当前浏览器无法使用 WebGPU，仍可查看原文摘答。');
    }
    worker = new Worker(new URL('./ask-worker.js', import.meta.url), {type:'module'});
    worker.onerror = () => disable('加载失败，仍可查看原文摘答。');
    worker.onmessage = ({data}) => {
      if (data.type === 'loading') {
        progress.textContent = '加载中 ' + Math.round((data.progress || 0) * 100) + '%';
      } else if (data.type === 'unavailable') {
        disable('模型加载失败，请检查网络和显存。原文摘答仍可用。');
      } else if (data.type === 'ready') {
        ready = true;
        progress.textContent = '模型已就绪。';
        generate();
      } else {
        busy = false;
        progress.textContent = '模型已就绪。';
        if (data.id !== version) return generate();
        if (!data.text) {
          progress.textContent = '整理失败，请参考原文。';
          return;
        }
        generated.replaceChildren(element('h3','本机 AI 整理 · 请核对原文'), element('p',data.text));
        generated.hidden = false;
      }
    };
    model.disabled = false;
    model.textContent = '停止本机 AI';
    progress.textContent = '正在加载模型…';
    worker.postMessage({type:'load'});
  } catch { disable('无法启用模型，仍可查看原文摘答。'); }
});

async function ask() {
  const id = ++version;
  const query = input.value.trim();
  output.hidden = generated.hidden = true;
  current = null;
  link.href = searchURL + (query ? '?q=' + encodeURIComponent(query) : '');
  if (!query) {
    status.textContent = '请输入问题。';
    return;
  }
  status.textContent = '正在查找相关笔记…';
  try {
    index ||= fetch(main.dataset.index, {credentials:'omit'}).then(response => {
      if (!response.ok) throw Error();
      return response.json();
    });
    const [articles, knowledge] = await Promise.allSettled([index, StudySearch.search(main, query)]);
    if (id !== version) return;
    if (articles.status === 'rejected') index = null;
    const posts = BlogRetrieval.search(articles.value || [], query, {limit:5, question:true});
    const study = knowledge.value || [];
    const first = study[0];
    const direct = first && (first.rank <= 3 || !posts.length);
    const related = study.slice(0, 3);
    const hits = (direct ? [...related, ...posts] : [...posts.slice(0, 3), ...related, ...posts.slice(3)]).slice(0, 5);
    const unavailable = [articles.status === 'rejected' && '文章', knowledge.status === 'rejected' && '知识库'].filter(Boolean);
    status.textContent = unavailable.length ? unavailable.join('和') + '索引暂时不可用。' : '';
    if (!hits.length) {
      status.textContent += '没有找到匹配的内容。试试更短的关键词或站内搜索。';
      return;
    }
    const extractBox = el('.extract');
    extractBox.replaceChildren();
    if (direct) {
      const line = element('p', first.snippet + ' ');
      line.append(source(first, '[1]'));
      extractBox.append(element('strong', first.post.title), line, StudySearch.sources(first));
    } else {
      const articles = hits.filter(hit => !hit.kind);
      const selection = extract(articles, query);
      if (!selection.length) extractBox.textContent = '相关内容以公式或代码为主，请打开下方笔记查看上下文。';
      selection.forEach(({i, text}) => {
        const line = element('p', text + ' ');
        line.append(source(articles[i], '[' + (hits.indexOf(articles[i])+1) + ']'));
        extractBox.append(line);
      });
    }
    const evidence = el('.evidence');
    evidence.replaceChildren();
    hits.forEach((hit,i) => {
      const more = element('details');
      const label = '[' + (i+1) + '] ' + hit.post.title + (hit.kind ? ' · ' + hit.section : '');
      more.append(element('summary', label), element('p', hit.snippet),
        hit.kind ? StudySearch.sources(hit) : source(hit, (hit.section || '查看原文') + ' →'));
      evidence.append(more);
    });
    current = {id, hits, query};
    output.hidden = false;
    generate();
  } catch {
    if (id !== version) return;
    index = null;
    status.textContent = '读取笔记失败，请重试。';
  }
}
el('form').addEventListener('submit', event => { event.preventDefault(); ask(); });
el('.questions').addEventListener('click', event => {
  if (event.target.tagName !== 'BUTTON') return;
  input.value = event.target.textContent;
  ask();
});
input.value = (new URLSearchParams(location.search).get('q') || '').slice(0,180);
if (input.value) ask();
