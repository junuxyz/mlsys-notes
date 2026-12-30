// The row grammar the figures share.
//   - names sit in a column on the left, and everything on the right shares one horizontal scale
//   - a tint is an amount, a solid hairline is one real thing (a token, a request), an outline contains what is in it
//   - blue is the base color. A second hue is only for a real comparison (ITL against TPOT), amber only for the one
//     thing that costs (startup, the first wait, the overflow), gray for context. What has a name needs no hue
//   - the drawing always shows what the text says. Pointing at it only reads a value or brings one row forward,
//     and a figure whose values are already on its marks does not react at all. Only bench-itl-tpot lets the reader
//     try the rule, in one place (the length of a pause), while every other mark stays as the text has it
// A figure is a function of its state. Each redraw is patched onto the marks already on screen, so a mark that
// changed glides to its new shape. Text never moves or counts, it switches at once.
import { mount, onWidth, h, s, reduced } from './folio.js';

export const BASE = 'var(--d1)', PAIR = 'var(--d3)', COST = 'var(--d5)', CONTEXT = 'var(--muted)';
export const tint = (c, k = 30) => `color-mix(in oklab, ${c} ${k}%, var(--stage))`;

const CSS = `
.fx{position:relative}
.fx svg{cursor:default;touch-action:pan-y;-webkit-tap-highlight-color:transparent;-webkit-user-select:none;user-select:none}
.fx svg:focus{outline:none}
.fx svg:focus-visible{outline:2px solid var(--accent-line);outline-offset:8px;border-radius:6px}
.fx .work{position:absolute;inset:0;visibility:hidden;pointer-events:none}
.fx text{font-size:var(--t-xs);fill:var(--ink-2);font-variant-numeric:tabular-nums}
.fx .name{font-size:var(--t-sm);font-weight:620;fill:var(--ink)}
.fx .num{font-size:var(--t-sm);font-weight:620;fill:var(--ink)}
.fx .quiet{fill:var(--muted)}
.fx .box{fill:none;stroke:var(--hair);stroke-width:1.2}
.fx .rule{stroke:var(--hair);stroke-width:1}
.fx .edge{stroke:var(--faint);stroke-width:1}
.fx .halo{paint-order:stroke;stroke:var(--stage);stroke-width:6px;stroke-linejoin:round}
/* quick while the pointer is on the figure, slower on the way back to rest */
.fx{--glide:420ms}
.fx.live{--glide:200ms}
.fx .tabs{position:absolute;top:-5px;right:0;display:flex;gap:2px}
.fx .tabs button{all:unset;cursor:pointer;padding:4px 7px;font-size:var(--t-sm);line-height:1.2;color:var(--muted);border-radius:5px;transition:color var(--d-fast)}
.fx .tabs button:last-child{margin-right:-7px}
.fx .tabs button:hover{color:var(--ink)}
.fx .tabs button[aria-pressed=true]{color:var(--ink);font-weight:620}
.fx .tabs button:focus-visible{outline:2px solid var(--accent-line)}
.fx rect,.fx circle,.fx path,.fx g{transition:d var(--glide) var(--ease),x var(--glide) var(--ease),y var(--glide) var(--ease),width var(--glide) var(--ease),height var(--glide) var(--ease),cx var(--glide) var(--ease),cy var(--glide) var(--ease),r var(--glide) var(--ease),rx var(--glide) var(--ease),opacity var(--glide) ease-out,fill var(--glide) ease-out,stroke var(--glide) ease-out}
.fx text{transition:opacity var(--glide) ease-out,fill var(--glide) ease-out}
.fx.still *{transition:none!important}
@media(prefers-reduced-motion:reduce){.fx *{transition:none!important}}`;

/** make `old`'s children match `neu`'s, reusing marks by data-k, or by tag and order when they have none */
function patch(old, neu) {
  const keyed = el => { const seen = {}; return [...el.children].map(c => [c.dataset.k || c.tagName + (seen[c.tagName] = (seen[c.tagName] || 0) + 1), c]); };
  const next = keyed(neu), want = new Set(next.map(([k]) => k)), have = new Map(keyed(old));
  // clear what is gone first: moving a mark in the tree would cut its glide short, so nothing kept may shift
  for (const [k, o] of have) if (!want.has(k)) { o.remove(); have.delete(k); }
  let at = old.firstElementChild;
  for (const [k, n] of next) {
    const o = have.get(k);
    if (!o) { old.insertBefore(n, at); continue; }
    for (const a of [...o.attributes]) if (!n.hasAttribute(a.name)) o.removeAttribute(a.name);
    for (const a of n.attributes) if (o.getAttribute(a.name) !== a.value) o.setAttribute(a.name, a.value);
    if (n.tagName === 'g') patch(o, n);
    else if (o.textContent !== n.textContent) o.textContent = n.textContent;
    if (o === at) at = at.nextElementSibling; else old.insertBefore(o, at);
  }
}

/** rows({aria, lab, draw}): draw(pen, W, state) returns the height. state is null at rest, lab is the width of the names. */
export function rows({ aria, lab = 130, draw }) {
  document.head.append(h('style', {}, CSS));
  const box = h('div', { class: 'fx still' }), svg = s('svg', { role: 'img', 'aria-label': aria }), work = s('svg', { class: 'work', 'aria-hidden': 'true' });
  box.append(svg, work); mount(box);
  let W = 0, state = null, entered = reduced, react = null, last = null;

  function render() {
    if (!W) return;
    const narrow = W < 520;
    const el = (tag, a, g = work) => s(tag, a, g);
    const pen = {
      narrow, x0: narrow ? 0 : lab,
      group: (k, on = true, low = .28) => el('g', { 'data-k': k, opacity: on ? 1 : low }),
      rect: (x, y, w, ht, fill, a = {}, g) => el('rect', { x, y, width: Math.max(0, w), height: Math.max(0, ht), fill, ...a }, g),
      box: (x, y, w, ht, a = {}, g) => el('rect', { class: 'box', x, y, width: Math.max(0, w), height: ht, rx: 8, ...a }, g),
      line: (cls, x1, y1, x2, y2, g) => el('line', { class: cls, x1, y1, x2, y2 }, g),
      el,
      text: (cls, x, y, text, anchor = 'start', g, a = {}) => el('text', { class: cls, x, y, 'text-anchor': anchor, text, ...a }, g),
      // a row's name, centered on the row's middle, with an optional second line
      name: (mid, text, sub) => {
        if (narrow) {
          const t = el('text', { class: 'name', x: 0, y: mid, text });
          if (sub) el('text', { class: 'quiet', x: t.getComputedTextLength() + 7, y: mid, text: sub });
          return;
        }
        el('text', { class: 'name', x: 0, y: mid + (sub ? -3 : 4.5), text });
        if (sub) el('text', { class: 'quiet', x: 0, y: mid + 12, text: sub });
      },
    };
    work.replaceChildren();
    const H = Math.ceil(draw(pen, W, state));
    for (const t of work.querySelectorAll(':scope > .halo')) work.append(t);   // spoken values sit on top, always in the same place
    patch(svg, work);
    work.replaceChildren();
    svg.setAttribute('width', W); svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  }

  // a new width redraws in place, without gliding
  onWidth(box, w => { W = w; box.classList.add('still'); render(); requestAnimationFrame(() => requestAnimationFrame(() => box.classList.remove('still'))); });

  // names are measured, so draw again once the real font is in
  document.fonts.ready.then(render);

  // On a reload, show the finished drawing immediately at the restored scroll position.
  if (parent !== window) {
    try { entered ||= parent.performance.getEntriesByType('navigation')[0]?.type === 'reload'; }
    catch { /* Cross-origin embed. */ }
  }
  function open() {
    entered = true; svg.style.opacity = '';
    for (const m of svg.querySelectorAll('rect,circle,path,text,line')) {
      if (m.matches('[opacity="0"]')) continue;
      const x = +(m.getAttribute('x') ?? m.getAttribute('cx') ?? 0), w = +(m.getAttribute('width') || 0);
      const opt = { duration: 300, delay: Math.max(0, x / W) * 150, easing: 'cubic-bezier(.2,.8,.2,1)', fill: 'backwards' };
      if (m.tagName !== 'rect' || m.matches('.box')) { m.animate([{ opacity: 0 }, { opacity: m.getAttribute('opacity') ?? 1 }], opt); continue; }
      const from = w > 24 ? ['scaleX(0)', '0 50%'] : ['scaleY(0)', '50% 50%'];
      m.style.transformBox = 'fill-box'; m.style.transformOrigin = from[1];
      m.animate([{ transform: from[0] }, { transform: 'none' }], opt);
    }
  }
  if (!entered) {
    svg.style.opacity = 0;
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); open(); } }, { threshold: .25 });
    io.observe(box);
  }

  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  let hold = 0;
  function set(next) {
    if (same(next, state)) return;
    state = next;
    box.classList.toggle('live', next != null);
    render();   // at once: browsers already send pointer moves once a frame, and a link in the text must never wait for one
  }
  return {
    svg, set, redraw: render,
    /** tabs(ids, pick): plain words in the top right corner that choose what is drawn. Returns show(id). */
    tabs(ids, pick) {
      const bs = ids.map(id => h('button', { type: 'button', onclick: () => pick(id) }, id.toUpperCase()));
      box.append(h('div', { class: 'tabs', role: 'group', 'aria-label': 'Workload' }, bs));
      return id => bs.forEach((b, i) => b.setAttribute('aria-pressed', ids[i] === id));
    },
    /** react(find): find(px, py, W) turns a place on the drawing into a state, or null for rest. Arrow keys work too. */
    react(find) {
      react = find;
      const go = (x, y) => { clearTimeout(hold); last = [x, y]; set(react(x, y, W)); };
      const at = e => { const b = svg.getBoundingClientRect(); go(e.clientX - b.left, e.clientY - b.top); };
      const rest = () => { last = null; set(null); };
      svg.addEventListener('pointermove', at);
      svg.addEventListener('pointerdown', at);
      // a finger that lifts leaves its state on screen long enough to read
      svg.addEventListener('pointerleave', e => { if (e.pointerType === 'touch') hold = setTimeout(rest, 2600); else rest(); });
      svg.addEventListener('pointercancel', rest);
      svg.tabIndex = 0;
      svg.addEventListener('keydown', e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
        if (e.key === 'Escape') return rest();
        if (!d) return;
        e.preventDefault();
        const H = +svg.getAttribute('height'), [x, y] = last || [W / 2, H / 2];
        go(Math.max(0, Math.min(W - 1, x + d[0] * W / 60)), Math.max(0, Math.min(H - 1, y + d[1] * H / 30)));
      });
      svg.addEventListener('blur', rest);
    },
  };
}
