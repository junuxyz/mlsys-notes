// A figure reports its own height, so its frame never scrolls.
(() => {
  const frames = [...document.querySelectorAll('iframe.viz-auto')];
  addEventListener('message', e => {
    const f = frames.find(f => f.contentWindow === e.source);
    if (f && e.data?.type === 'viz-height') f.style.height = e.data.height + 'px';
  });
})();
