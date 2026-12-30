// The timeline rail: time runs down a hairline, each step sits over its span, and the rail names the step being read.
(() => {
  const T = s => { const [h, m, x] = s.split(':').map(Number); return h * 3600 + m * 60 + x; };
  // a length of time: 46s, 2m 56s, 3m
  const dur = v => { const r = Math.round(v), m = Math.floor(r / 60), x = r % 60; return v < 1 ? '<1s' : [m && m + 'm', x && x + 's'].filter(Boolean).join(' '); };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const smooth = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  for (const box of document.querySelectorAll('.tl')) {
    const labels = (box.dataset.labels || '').split('|').map(s => s.trim());
    const steps = [...box.querySelectorAll('h2,h3,h4')].map((h, i) => {
      const m = [labels[i], h.textContent].join(' ').match(/\((\d{1,2}:\d\d:\d\d)(?:\s*[–-]\s*(\d{1,2}:\d\d:\d\d))?\)/);
      return m && { h, a: T(m[1]), b: T(m[2] || m[1]) };
    }).filter(Boolean);
    if (!steps.length) continue;
    steps.forEach((s, i) => s.label = labels[i]?.replace(/\s*\(\d{1,2}:.*$/, '') || s.h.textContent.replace(/\(.*$/, '').replace(/^\d+\.\s*/, '').trim());
    const T0 = steps[0].a, D = steps.at(-1).b - T0;
    const go = s => { const y = s.h.getBoundingClientRect().top + scrollY - 28; scrollTo({ top: y, behavior: smooth ? 'smooth' : 'auto' }); };

    // the rail, for wide screens: the startup to scale, one segment per step, and one label for the step being read.
    // It changes only when the reader moves to another step; nothing moves while they read.
    const rail = el('aside', 'tl-rail'), stick = el('div', 'tl-stick'), track = el('div', 'tl-track');
    rail.setAttribute('aria-label', 'How long each step took, to scale');
    const label = el('div', 'tl-label'), lname = el('div', 'tl-label-name'), ldur = el('div', 'tl-label-dur');
    label.append(lname, ldur);
    steps.forEach(s => {
      s.seg = el('span', 'tl-seg');
      s.hit = el('a', 'tl-hit'); s.hit.href = '#' + s.h.id; s.hit.setAttribute('aria-label', `${s.label}, ${dur(s.b - s.a)}`);
      s.hit.addEventListener('click', e => { e.preventDefault(); go(s); });
      s.hit.addEventListener('pointerenter', () => show(s, true));
      s.hit.addEventListener('pointerleave', () => show(steps[Math.max(0, k)], false));
      track.append(s.seg, s.hit);
    });
    const total = el('div', 'tl-total', `${dur(D)} total`);
    track.append(label, total); stick.append(track); rail.append(stick);

    // the strip, for narrow screens
    const bar = el('div', 'tl-bar'), bl = el('span', 'tl-bar-step'), bc = el('span', 'tl-bar-clock'), bt = el('span', 'tl-bar-track'), bf = el('span', 'tl-bar-fill');
    bt.append(bf); bar.append(bl, bc, bt);
    box.prepend(rail, bar);

    let H = 0, k = -2;
    const y = t => (t - T0) / D * H;
    function show(s, peek) {
      lname.textContent = s.label; ldur.textContent = dur(s.b - s.a);
      const height = label.offsetHeight;
      label.style.transform = `translateY(${Math.min(H - height, Math.max(0, y((s.a + s.b) / 2) - height / 2))}px)`;
      label.classList.toggle('peek', peek);
    }
    const layout = () => {
      H = track.clientHeight;
      if (!H) return;
      steps.forEach(s => {
        const top = y(s.a), h = Math.max(2, y(s.b) - top - 3);
        s.seg.style.top = top + 'px'; s.seg.style.height = h + 'px';
        s.hit.style.top = top - 2 + 'px'; s.hit.style.height = Math.max(10, h + 4) + 'px';
      });
      k = -2; update();
    };
    const update = () => {
      const L = innerHeight * .38;
      let n = -1;
      steps.forEach((s, i) => { if (s.h.getBoundingClientRect().top <= L) n = i; });
      if (n === k) return;
      k = n;
      steps.forEach((s, i) => s.seg.dataset.state = i === k ? 'on' : i < k ? 'past' : '');
      const s = steps[Math.max(0, k)];
      show(s, false);
      bl.textContent = s.label; bc.textContent = dur(s.b - s.a);
      bf.style.transform = `scaleX(${k < 0 ? 0 : (s.b - T0) / D})`;
    };
    new ResizeObserver(layout).observe(track);
    let raf = 0;
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; update(); }); }, { passive: true });
    layout();
  }
})();
