// P50, P90 and P99 against the concurrency limit, one workload at a time. A request in 8K1K carries eight times the
// input of one in 1K1K, so the same limit is a different load and the workloads are not drawn on top of each other.
import { lines } from './lines.js';
import { fmt } from './folio.js';
import { DATA } from './bench-data.js';

const metric = document.body.dataset.metric, itl = metric === 'itl', CS = Object.keys(DATA).map(Number);

lines({
  ids: ['1k1k', '1k8k', '8k1k'], home: '8k1k',
  aria: `${itl ? 'Inter-token latency' : 'Time per output token'} in ms at P50, P90 and P99 for concurrency limits 1 to 512, one workload at a time. ` + (itl
    ? 'For 8K1K the P99 jumps from 8 ms at C8 to 98 ms at C16, and the P90 follows at C128, while the median stays under 34 ms.'
    : 'The three percentiles stay close together at every limit. For 8K1K at C512 they are 69, 74 and 76 ms.'),
  y: { title: itl ? 'Inter-token latency (ms)' : 'Time per output token (ms)', max: () => itl ? 120 : 80, step: () => 20, tick: String },
  // every limit doubles the last, so they sit at equal steps
  x: { title: 'Concurrency limit', max: CS.length - 1, ticks: CS.map((c, i) => [i, String(c)]), says: q => String(q.c) },
  series: id => [['P50', 'blue'], ['P90', 'teal'], ['P99', 'amber']].map(([k, hue]) => ({ k, hue, runs: CS.map((c, i) => ({ c, x: i, y: DATA[c][id][metric + k] })) })),
  say: (s, q) => `${s.k}  ${fmt(q.y, 2)} ms`,
});
