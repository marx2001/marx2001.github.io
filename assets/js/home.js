(() => {
  const cover = document.querySelector('.home-cover');
  if (!cover) return;

  let distance = 0;
  let frame = 0;
  let last = -1;
  let compact = false;

  function smoothstep(value) {
    const t = Math.max(0, Math.min(1, value));
    return t * t * (3 - 2 * t);
  }

  function render() {
    frame = 0;
    const fraction = distance ? Math.max(0, Math.min(1, window.scrollY / distance)) : 0;
    if (fraction === last) return;
    last = fraction;

    // Stagger the two drawings to avoid doubled outlines. No timers or wheel capture.
    const openArt = 1 - smoothstep(fraction / .5);
    const compactArt = smoothstep((fraction - .16) / .84);
    cover.style.setProperty('--open-art', openArt.toFixed(5));
    cover.style.setProperty('--compact-art', compactArt.toFixed(5));

    // Keep one title position between the thresholds, even on a bouncy trackpad.
    const next = compact ? fraction > .18 : fraction >= .30;
    if (compact !== next) {
      compact = next;
      cover.classList.toggle('is-compact', compact);
    }
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(render);
  }

  function measure() {
    // Finish while the banner is still visible, including short category pages.
    const scrollable = document.documentElement.scrollHeight - document.documentElement.clientHeight;
    distance = Math.max(0, Math.min(cover.offsetHeight * .47, scrollable));
    schedule();
  }

  function restore() {
    cover.classList.remove('is-ready');
    measure();
    requestAnimationFrame(() => cover.classList.add('is-ready'));
  }

  window.addEventListener('scroll', schedule, {passive:true});
  window.addEventListener('resize', measure);
  window.addEventListener('pageshow', restore);
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(measure);
    observer.observe(cover);
    observer.observe(document.body);
  }
  restore();
})();
