// The one line chart. Every chart that draws lines goes through here, so they share all of this:
//   - the frame: y title top left, workload words top right, the same margins and height, hairlines at every y tick, x title
//     bottom right, each line named at its right end
//   - the marks: a 2 px line that only connects, a dot for every measured run
//   - the ring: it sits on the one point to read. At rest that is the run the text singles out, if it does
//   - pointing: a hairline snaps to the nearest run, its x value turns bold on the axis, every line says its value there
//     and the ring goes to the line nearest the pointer. A number in the text does the same and fades the other lines
//   - a limit on x: one stronger line with its name. Runs that meet it are blue, runs past it are amber
// A chart only brings its data, its colors and its words.
import { rows } from './rows.js';
import { fmt } from './folio.js';

const OK = 'blue', PAST = 'amber', color = h => `var(--${h})`, ink = h => `var(--${h}-ink)`;
const L = 34, R = 44, TOP = 38, GAP = 15;

/** lines({aria, ids, home, y, x, series, limit, mark, names, say})
    y {title, max(id), step(id), tick(v)}   x {title, max, ticks: [[at, text]], says(run)}
    series(id) -> [{k, hue, runs: [{c, x, y}]}] in the same order of runs   limit {at, says}
    mark(id) -> the c to ring at rest   names(run, narrow): whether a run is named on the line   say(series, run) */
export function lines({ aria, ids, home, y: Y, x: X, series, limit, mark, names, say }) {
  let geo = null, show = () => {};
  const hue = (s, q) => limit ? (q.x >= limit.at ? OK : PAST) : s.hue;

  const fig = rows({
    aria, lab: 0,
    draw(p, W, st) {
      const id = st?.id || home, list = series(id), max = Y.max(id), bottom = p.narrow ? 280 : 350, right = W - R;
      const x = v => L + v / X.max * (right - L), y = v => bottom - v / max * (bottom - TOP), at = st ? st.i : -1;
      const put = (cls, x, y, says, anchor, k, a = {}) => p.text(cls, x, y, says, anchor, undefined, { 'data-k': k, ...a });
      const wide = (cls, says) => { const t = p.text(cls, 0, 0, says), w = t.getComputedTextLength(); t.remove(); return w; };
      geo = { x, y, list, bottom }; show(id);

      put('name', 0, 11, Y.title, 'start', 'yt'); put('name', right, bottom + 40, X.title, 'end', 'xt');
      for (let v = 0; v <= max; v += Y.step(id)) {
        p.line(v ? 'rule' : 'edge', L, y(v) + .5, right, y(v) + .5);
        put('quiet', L - 9, y(v) + 4, Y.tick(v), 'end', 'y' + v);
      }
      const now = st && x(list[0].runs[at].x);
      for (const [v, says] of X.ticks) if (!st || Math.abs(x(v) - now) > 27) put('quiet', x(v), bottom + 19, says, 'middle', 'x' + v);
      if (st) put('num', now, bottom + 19, X.says(list[0].runs[at]), 'middle', 'xnow');

      if (limit) {
        const v = x(limit.at);
        p.line('edge', v + .5, TOP, v + .5, bottom);
        put('quiet halo', v + 8, TOP + 13, limit.says, 'start', 'limit');
        // one paint for the whole line, changing exactly at the limit
        const g = p.el('linearGradient', { id: 'limit', gradientUnits: 'userSpaceOnUse', x1: v - .5, x2: v + .5, y1: 0, y2: 0 });
        p.el('stop', { offset: 0, 'stop-color': color(PAST) }, g); p.el('stop', { offset: 1, 'stop-color': color(OK) }, g);
      }
      p.rect((st ? now : right) - .5, TOP, 1, bottom - TOP, 'var(--faint)', { 'data-k': 'guide', opacity: st ? 1 : 0 });

      for (const s of list) {
        const g = p.group(s.k, !st?.pin || st.k === s.k, .35);
        p.el('path', { d: 'M' + s.runs.map(q => `${x(q.x).toFixed(1)} ${y(q.y).toFixed(1)}`).join('L'), fill: 'none', stroke: limit ? 'url(#limit)' : color(s.hue), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, g);
        s.runs.forEach((q, i) => p.el('circle', { cx: x(q.x), cy: y(q.y), r: i === at ? 5 : 3.2, fill: color(hue(s, q)), stroke: 'var(--stage)', 'stroke-width': 1.5 }, g));
      }

      // the ring: on the marked run at rest, on the run being read while pointing
      const rest = mark?.(id), on = st ? list.find(s => s.k === st.k) : list.at(-1);
      const q0 = st ? on.runs[at] : on.runs.find(q => q.c === rest) || on.runs.at(-1);
      p.el('circle', { 'data-k': 'ring', cx: x(q0.x), cy: y(q0.y), r: 9.5, fill: 'none', stroke: color(hue(on, q0)), 'stroke-width': 1.6, opacity: st || rest ? 1 : 0 });

      // words that would collide move apart, lowest first
      const spread = ys => { const o = []; let last = bottom + 9; for (const i of ys.map((_, i) => i).sort((a, b) => ys[b] - ys[a])) last = o[i] = Math.min(ys[i] + 4, last - GAP); return o; };
      const falls = list[0].runs[0].x > list[0].runs.at(-1).x;    // more load is further left: speed against throughput
      if (list.length > 1) {
        const ends = spread(list.map(s => y(s.runs.at(-1).y)));
        list.forEach((s, j) => put('num halo', right + 10, ends[j], s.k, 'start', 'end' + s.k, { style: `fill:${ink(s.hue)}`, opacity: at > s.runs.length - 3 ? 0 : 1 }));
      }
      let clear = () => true;
      if (st) {
        const says = list.map(s => say(s, s.runs[at])), ys = spread(list.map(s => y(s.runs[at].y))), left = !falls && at > 3;
        let sx = now + (left ? -15 : 15), up = 0;
        if (falls) {   // above the line, and still above it when the edge pushes the words back over it
          const w = wide('num', says[0]); sx = Math.min(sx, W - w);
          up = Math.min(...list[0].runs.filter(q => q.c >= list[0].runs[at].c && x(q.x) >= sx - 40).map(q => y(q.y))) - 14 - ys[0];
          clear = q => x(q.x) + 42 < sx || x(q.x) > sx + w || Math.abs(y(q.y) - 8 - ys[0] - up) > 15;
        }
        list.forEach((s, j) => put((!st.pin || st.k === s.k ? 'num' : 'quiet') + ' halo', sx, ys[j] + up, says[j], left ? 'end' : 'start', 'say' + s.k, { style: `fill:${ink(hue(s, s.runs[at]))}` }));
      }
      // runs named on the line, the ringed one in bold
      if (names) for (const q of on.runs) {
        if (!st && q === q0) put('num halo', x(q.x) + 13, y(q.y) - 11, 'C' + q.c, 'start', 'name' + q.c);
        else if (names(q, p.narrow) && !(st && q === q0) && clear(q)) put('quiet halo', x(q.x) + 8, y(q.y) - 8, 'C' + q.c, 'start', 'name' + q.c);
      }
      return bottom + 45;
    },
  });

  show = fig.tabs(ids, id => { home = id; fig.redraw(); }); show(home);
  const near = (a, d) => a.reduce((m, v, i) => d(v) < d(a[m]) ? i : m, 0);
  fig.react((px, py) => {
    if (!geo || py > geo.bottom + 28 || py < 22) return null;
    const i = near(geo.list[0].runs, q => Math.abs(geo.x(q.x) - px));
    return { id: home, i, k: geo.list[near(geo.list, s => Math.abs(geo.y(s.runs[i].y) - py))].k };
  });

  // the numbers in the post that point here: <button data-plot="bench-tpot" data-point="8k1k 32 P99">
  const frame = window.frameElement, name = location.pathname.split('/').pop().replace('.html', '');
  for (const b of frame?.ownerDocument.querySelectorAll(`button[data-plot="${name}"]`) || []) {
    const [id, c, k] = b.dataset.point.split(' ');
    const read = () => {
      const list = series(id), s = list.find(s => s.k === k) || list[0];
      fig.set({ id, i: s.runs.findIndex(q => q.c === +c), k: s.k, pin: list.length > 1 });
    };
    b.onpointerenter = e => { if (e.pointerType !== 'touch') read(); };
    b.onpointerleave = e => { if (e.pointerType !== 'touch') fig.set(null); };
    b.onfocus = read;
    b.onblur = () => fig.set(null);
    b.onclick = () => { b.focus({ preventScroll: true }); read(); frame.scrollIntoView({ block: 'nearest' }); };
  }
}
