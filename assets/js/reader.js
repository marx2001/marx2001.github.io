(() => {
  const reader = document.getElementById('reader');
  const body = reader.querySelector('#post-body');
  const title = document.querySelector('.post-heading h1');
  const outline = reader.querySelector('.reader-outline');
  const toggle = outline.querySelector('button');
  const toc = outline.querySelector('nav');
  const back = reader.querySelector('.reader-top');
  const resume = reader.querySelector('.reader-resume');
  const progress = reader.querySelector('.reader-progress');

  // Some older notes repeat the front matter title as their first Markdown heading.
  const first = body.firstElementChild;
  if (first?.matches('h1,h2')) {
    const heading = first.textContent.trim();
    const topic = title.textContent.trim().split('：').pop();
    if (heading === title.textContent.trim() || heading === topic) {
      if (first.id) {
        const anchor = document.createElement('span');
        anchor.id = first.id;
        first.before(anchor);
      }
      first.remove();
    }
  }

  // Leave the theme's pre, highlighter, scrollbar and copy button untouched.
  for (const block of body.querySelectorAll('div.highlighter-rouge, figure.highlight')) {
    const code = block.querySelector('pre code');
    if (!code || block.closest('details') || code.textContent.split('\n', 202).length <= 201) continue;
    const fold = document.createElement('details');
    fold.className = 'long-source';
    fold.open = true;
    const summary = document.createElement('summary');
    summary.setAttribute('aria-label', '长代码折叠开关');
    block.before(fold);
    fold.append(summary, block);
  }

  const sections = Array.from(body.querySelectorAll('h1,h2,h3,h4'))
    .filter(node => !node.closest('pre') && node.textContent.trim());
  const links = [];
  function showMenu(open) {
    toggle.setAttribute('aria-expanded', String(open));
    toggle.textContent = open ? '关闭' : '目录';
  }

  if (sections.length > 1) {
    outline.hidden = false;
    reader.classList.add('has-outline');
    const level = Math.min(...sections.map(node => Number(node.tagName[1])));
    sections.forEach((section, index) => {
      section.id ||= 'reader-section-' + index;
      const link = document.createElement('a');
      link.textContent = section.textContent.trim();
      link.href = '#' + encodeURIComponent(section.id);
      link.style.setProperty('--depth', Math.min(2, Number(section.tagName[1]) - level));
      links.push(link);
      toc.append(link);
    });
    toggle.addEventListener('click', () => showMenu(toggle.getAttribute('aria-expanded') !== 'true'));
    document.addEventListener('click', event => {
      if (!toggle.contains(event.target)) showMenu(false);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
        showMenu(false);
        toggle.focus();
      }
    });
  }

  const articlePath = new URL(reader.querySelector('.reader-save').dataset.path, location.href).pathname;
  const storageKey = 'reading:' + articlePath;
  function savePosition() {
    if (!window.scrollY || reader.dataset.recording === 'false') return;
    try {
      const distance = body.getBoundingClientRect().bottom - innerHeight;
      if (distance < 60) {
        localStorage.removeItem(storageKey);
      } else if (scrollY > 300) {
        localStorage.setItem(storageKey, String(Math.round(scrollY)));
      }
    } catch {
      // Private browsing can disable site storage.
    }
  }
  if (!location.hash && reader.dataset.recording !== 'false') {
    let position;
    try { position = Number(localStorage.getItem(storageKey)); } catch { /* Optional. */ }
    if (position > 300) {
      resume.hidden = false;
      resume.addEventListener('click', () => {
        resume.hidden = true;
        window.scrollTo(0, position);
      });
    }
  }

  let active = -1;
  function updateSection() {
    if (!links.length) return;
    const next = sections.findIndex(node => node.getBoundingClientRect().top > 122);
    const current = next === -1 || innerHeight + scrollY >= document.documentElement.scrollHeight - 2
      ? sections.length - 1 : Math.max(0, next - 1);
    if (current === active) return;
    links[active]?.removeAttribute('aria-current');
    active = current;
    const link = links[current];
    link.setAttribute('aria-current', 'location');
    if (link.offsetTop < toc.scrollTop || link.offsetTop + link.offsetHeight > toc.scrollTop + toc.clientHeight) {
      toc.scrollTop = link.offsetTop - toc.clientHeight / 3;
    }
  }

  let pending = false;
  let saveTimer;
  function updateReader() {
    pending = false;
    const end = body.getBoundingClientRect().bottom + scrollY - innerHeight;
    progress.style.transform = 'scaleX(' + (end > 0 ? Math.min(1, scrollY / end) : 0) + ')';
    back.hidden = scrollY < 340;
    updateSection();
  }
  window.addEventListener('scroll', () => {
    if (!pending) {
      pending = true;
      requestAnimationFrame(updateReader);
    }
    clearTimeout(saveTimer);
    saveTimer = setTimeout(savePosition, 500);
  }, {passive: true});
  window.addEventListener('pagehide', savePosition);
  new ResizeObserver(updateReader).observe(body);
  back.addEventListener('click', () => { window.scrollTo(0, 0); });
  updateReader();

  async function copyFormula(tex, button) {
    try {
      await navigator.clipboard.writeText(tex);
    } catch {
      const field = document.createElement('textarea');
      field.readOnly = true;
      field.value = tex;
      field.style.cssText = 'position:fixed;left:-9999px;top:0';
      document.body.append(field);
      try {
        field.select();
        if (!document.execCommand('copy')) throw new Error('Clipboard unavailable');
      } catch {
        window.prompt('请手动复制 LaTeX 源码', tex);
        return;
      } finally {
        field.remove();
        button.focus({preventScroll: true});
      }
    }
    button.classList.add('did-copy');
    button.setAttribute('aria-label', '已复制 LaTeX');
    clearTimeout(button.resetLabel);
    button.resetLabel = setTimeout(() => {
      button.classList.remove('did-copy');
      button.setAttribute('aria-label', '复制 LaTeX');
    }, 1800);
  }

  // Keep TeX as authored. SVG text and accessibility annotations are lossy.
  const startup = window.MathJax?.startup;
  const initialHash = location.hash;
  Promise.resolve(startup?.promise).then(() => {
    for (const item of startup?.document?.getMathItemsWithin(body) || []) {
      const formula = item.typesetRoot;
      if (!item.math || !formula || formula.closest('.reader-equation,pre,code')) continue;
      const wrapper = document.createElement('span');
      wrapper.className = item.display ? 'reader-equation equation-block' : 'reader-equation equation-inline';
      const button = document.createElement('button');
      button.className = 'math-copy';
      button.type = 'button';
      button.title = '复制 LaTeX';
      button.setAttribute('aria-label', button.title);
      button.addEventListener('click', () => copyFormula(item.math, button));
      formula.before(wrapper);
      wrapper.append(formula, button);
    }
    // Navigate only after the equation controls have settled into the layout.
    if (!initialHash || location.hash !== initialHash) return;
    let target;
    try { target = document.getElementById(decodeURIComponent(initialHash.slice(1))); }
    catch { return; }
    if (target && reader.contains(target)) target.scrollIntoView({block: 'start'});
  });

  const images = Array.from(body.querySelectorAll('img')).filter(img => !img.closest('a,button'));
  if (!images.length || !window.HTMLDialogElement) return;
  const viewer = document.createElement('dialog');
  viewer.className = 'reader-viewer';
  viewer.setAttribute('aria-label', '图片预览');
  const preview = document.createElement('img');
  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = '×';
  close.setAttribute('aria-label', '关闭图片预览');
  viewer.append(preview, close);
  reader.append(viewer);
  viewer.addEventListener('click', () => viewer.close());
  images.forEach(image => {
    image.classList.add('reader-zoom');
    image.tabIndex = 0;
    image.setAttribute('role', 'button');
    image.setAttribute('aria-label', '放大图片 ' + image.alt);
    image.addEventListener('click', () => {
      preview.src = image.currentSrc || image.src;
      preview.alt = image.alt;
      viewer.showModal();
    });
    image.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        image.click();
      }
    });
  });
})();
