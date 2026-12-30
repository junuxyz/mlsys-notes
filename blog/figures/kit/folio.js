// The base every figure stands on: DOM builders, numbers, size reporting and the entrance.

const PAINT = new Set(['fill', 'stroke']);
export const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

function apply(el, attrs) {
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === 'text') el.textContent = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') for (const [p, x] of Object.entries(v)) p.startsWith('--') ? el.style.setProperty(p, x) : el.style[p] = x;
    // CSS variables only resolve in style, not in presentation attributes
    else if (PAINT.has(k) && v.includes('var(')) el.style.setProperty(k, v);
    else el.setAttribute(k, v);
  }
  return el;
}
/** HTML element: h('div', {class, style, onclick}, ...children) */
export function h(tag, attrs, ...kids) {
  const el = apply(document.createElement(tag), attrs);
  el.append(...kids.flat());
  return el;
}
/** SVG element, appended to parent when given */
export function s(tag, attrs, parent) {
  const el = apply(document.createElementNS('http://www.w3.org/2000/svg', tag), attrs);
  parent?.append(el);
  return el;
}

export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const scale = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
export const fmt = (v, d = 0) => v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });

/** put the figure on its page and keep the post's frame as tall as the drawing (theme/figure.js listens), so it never scrolls */
export function mount(box) {
  document.body.append(h('div', { class: 'plate' }, box));
  if (parent === window) return;
  document.documentElement.classList.add('embedded');
  let last = 0;
  new ResizeObserver(() => {
    const height = Math.ceil(document.body.getBoundingClientRect().height) + 2;
    if (height > 2 && Math.abs(height - last) > 1) parent.postMessage({ type: 'viz-height', height: last = height }, '*');
  }).observe(document.body);
}
/** call fn(width) now and whenever the width of el changes */
export function onWidth(el, fn) {
  let w = 0;
  const run = () => { const x = el.clientWidth; if (x && x !== w) fn(w = x); };
  new ResizeObserver(run).observe(el);
  run();
}

/** A figure builds itself once, the first time it scrolls into view. Marks opt in with data-enter: draw (a path traces itself),
    grow (a bar opens from its left edge), pop (a dot scales up) or fade. --at (ms) delays a mark, so a figure orders its own build. */
export function entrance(el) {
  if (reduced) return;
  const root = document.documentElement;
  root.classList.add('entering');
  const play = () => {
    root.classList.remove('entering');
    for (const m of el.querySelectorAll('[data-enter]')) {
      const kind = m.dataset.enter, duration = +(m.dataset.ms || { fade: 360, pop: 320 }[kind] || 900);
      const opt = { duration, delay: +m.style.getPropertyValue('--at'), easing: 'cubic-bezier(.16,1,.3,1)', fill: 'backwards' };
      m.style.transformBox = 'fill-box';
      m.style.transformOrigin = kind === 'grow' ? 'left center' : 'center';
      if (kind === 'draw') {
        const L = m.getTotalLength(), strokeDasharray = `${L} ${L}`;
        m.animate([{ strokeDasharray, strokeDashoffset: L }, { strokeDasharray, strokeDashoffset: 0 }], { ...opt, easing: 'cubic-bezier(.45,0,.25,1)' });
      } else if (kind === 'grow') m.animate([{ transform: 'scaleX(0)' }, { transform: 'none' }], opt);
      else if (kind === 'pop') m.animate([{ transform: 'scale(0)', opacity: 0 }, { transform: 'none', opacity: 1 }], opt);
      else m.animate([{ opacity: 0 }, { opacity: 1 }], { ...opt, easing: 'ease-out' });
    }
  };
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); requestAnimationFrame(play); } }, { threshold: .35 });
  io.observe(el);
}
