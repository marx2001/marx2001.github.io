(() => {
  const bar = document.getElementById('mainNav');
  const toggle = bar.querySelector('.navbar-toggler');
  const menu = document.getElementById('navbarResponsive');
  function setOpen(open) {
    toggle.setAttribute('aria-expanded', String(open));
    menu.classList.toggle('show', open);
  }
  toggle.addEventListener('click', () => setOpen(!menu.classList.contains('show')));
  document.addEventListener('click', event => {
    if (!bar.contains(event.target)) setOpen(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') setOpen(false);
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      const input = document.querySelector('#search-input, #knowledge-query');
      if (input) input.focus();
      else location.assign(bar.querySelector('a[href$="/search/"]').href);
    }
  });

  // Match the original desktop navigation, including its reveal on upward scroll.
  const desktop = matchMedia('(min-width: 992px)');
  let lastY = window.scrollY;
  function updateBar() {
    const fixed = desktop.matches && scrollY > bar.offsetHeight;
    bar.classList.toggle('is-fixed', fixed);
    bar.classList.toggle('is-visible', fixed && scrollY < lastY);
    lastY = scrollY;
  }
  window.addEventListener('scroll', updateBar, {passive:true});
  desktop.addEventListener('change', () => {
    setOpen(false);
    updateBar();
  });
})();
