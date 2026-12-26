(() => {
  const page = document.getElementById('academic');
  const controls = page.querySelector('.academic-languages');
  const panels = page.querySelectorAll('[data-ac-content]');
  const preference = 'academic-language';

  function selectLanguage(language) {
    for (const panel of panels) {
      panel.hidden = panel.lang !== language;
      if (!panel.hidden && panel.dataset.acTitle) document.title = panel.dataset.acTitle;
      for (const section of panel.querySelectorAll('[data-ac-anchor]')) {
        if (panel.hidden) section.removeAttribute('id');
        else section.id = section.dataset.acAnchor;
      }
    }
    for (const control of controls.querySelectorAll('button')) {
      control.setAttribute('aria-pressed', String(control.dataset.acLang === language));
    }
    for (const link of page.querySelectorAll('[data-ac-link]')) {
      link.search = language === 'en' ? '?lang=en' : '';
    }
  }

  let storedLanguage;
  try {
    storedLanguage = sessionStorage.getItem(preference);
  } catch {
    // Direct language links also work when browser storage is disabled.
  }
  const initial = new URLSearchParams(location.search).get('lang') || storedLanguage;
  selectLanguage(initial === 'en' ? 'en' : 'zh');
  controls.hidden = false;

  controls.addEventListener('click', event => {
    const language = event.target.dataset.acLang;
    if (!language) return;
    selectLanguage(language);
    const current = new URL(location.href);
    current.searchParams.set('lang', language);
    history.replaceState(history.state, '', current);
    try {
      sessionStorage.setItem(preference, language);
    } catch {
      // The URL still records the selected language.
    }
  });

  for (const button of page.querySelectorAll('[data-ac-copy]')) {
    button.hidden = false;
    button.addEventListener('click', async () => {
      const entry = button.closest('article');
      const bibtex = entry.querySelector('pre');
      const feedback = entry.querySelector('[role="status"]');
      const english = entry.closest('[data-ac-content]').lang === 'en';
      try {
        await navigator.clipboard.writeText(bibtex.textContent);
        feedback.textContent = english ? 'Copied' : '已复制';
      } catch {
        entry.querySelector('details').open = true;
        const range = document.createRange();
        range.selectNodeContents(bibtex);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        feedback.textContent = english ? 'Selected. Copy manually.' : '已选中，请手动复制';
      }
    });
  }
})();
