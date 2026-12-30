import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { watch, createReadStream } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const blog = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(blog, 'dist');
const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.pdf': 'application/pdf', '.avif': 'image/avif', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf' };
const watching = process.argv.includes('--watch');
const clients = new Set();

const repo = path.dirname(blog);
const cache = new Map();
const createSite = watching && (await import('./build.mjs')).createSite;
let site = watching && await createSite({ dev: true });
const reloadScript = `<script>
  const events = new EventSource('/__reload');
  events.onmessage = ({ data }) => {
    if (data === 'css') {
      const link = document.querySelector('link[href^="theme/style.css"]');
      const next = link.cloneNode();
      next.href = 'theme/style.css?v=' + Date.now();
      next.onload = () => link.remove();
      link.after(next);
    } else if (data === '*' || data === decodeURIComponent(location.pathname.slice(1))) {
      location.reload();
    }
  };
</script>`;

function inside(dir, name) {
  const file = path.resolve(dir, name);
  return file.startsWith(dir + path.sep) ? file : null;
}

function staticFile(name) {
  if (!watching) return inside(root, name);
  if (name.startsWith('theme/katex/')) return inside(path.join(blog, 'node_modules/katex/dist'), name.slice(12));
  if (name.startsWith('theme/')) return inside(path.join(blog, 'theme'), name.slice(6));
  if (name.startsWith('figures/kit/')) return inside(path.join(blog, 'figures/kit'), name.slice(12));
  if (name.startsWith('figures/') && name.endsWith('.html')) {
    const key = name.slice(8, -5);
    const source = site.posts.find(post => Object.hasOwn(post.figures || {}, key))?.figures[key];
    if (source) return inside(blog, source);
  }
  if (name.startsWith('assets/') && site.assetCopies.has(name.slice(7))) return inside(repo, name.slice(7));
}

const server = http.createServer(async (req, res) => {
  if (watching && req.url === '/__reload') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' });
    res.write(': connected\n\n');
    clients.add(res);
    res.on('close', () => clients.delete(res));
    return;
  }
  try {
    const name = decodeURIComponent(new URL(req.url, 'http://localhost').pathname.slice(1)) || 'index.html';
    if (watching && site.pages.has(name)) {
      if (!cache.has(name)) cache.set(name, site.pages.get(name)().replace('</body>', reloadScript + '</body>'));
      res.writeHead(200, { 'Content-Type': types['.html'], 'Cache-Control': 'no-store' });
      return res.end(cache.get(name));
    }
    const file = staticFile(name);
    const info = file && await stat(file).catch(() => null);
    if (!info?.isFile()) return res.writeHead(404).end('Not found');
    const etag = `W/"${info.size}-${info.mtimeMs}"`;
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('ETag', etag);
    if (req.headers['if-none-match'] === etag) return res.writeHead(304).end();
    res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream', 'Content-Length': info.size });
    createReadStream(file).on('error', () => res.destroy()).pipe(res);
  } catch (error) {
    console.error(error);
    res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' }).end(error.message);
  }
});
let port = Number(process.env.PORT || 4321);
server.on('error', error => {
  if (error.code !== 'EADDRINUSE' || process.env.PORT || port >= 4331) throw error;
  server.listen(++port, '127.0.0.1');
});
server.on('listening', () => console.log(`Local: http://127.0.0.1:${server.address().port}`));
server.listen(port, '127.0.0.1');

async function refresh(files) {
  if (files.every(file => file === 'blog/theme/style.css')) return 'css';
  const [file] = files;
  if (files.length === 1 && site.markdownBySource.has(file)) {
    const before = site.markdownBySource.get(file);
    const after = await readFile(path.join(repo, file), 'utf8').catch(() => '');
    if (before === after) return;
    // A new title can change the home page and adjacent post links.
    const heading = text => text.trimStart().split(/\r?\n/, 2).join('\n');
    if (after.trim() && heading(before) === heading(after)) {
      site.markdownBySource.set(file, after);
      const page = site.posts.find(post => post.source === file).slug + '.html';
      cache.delete(page);
      cache.delete('index.html');
      return page;
    }
  }
  const inlineAssets = ['blog/figures/bench-cover.html', 'blog/figures/kit/folio.css'];
  if (files.some(file => inlineAssets.includes(file) || file.endsWith('.md') || file === 'blog/posts.json' || file.startsWith('blog/flags/'))) {
    site = await createSite({ dev: true });
  }
  cache.clear();
  return '*';
}

if (watching) {
  const pending = new Set();
  let timer, queue = Promise.resolve();
  watch(repo, { recursive: true }, (_, filename) => {
    const file = filename?.split(path.sep).join('/');
    if (!file || /(^|\/)(\.[^/]*|node_modules|dist)(\/|$)/.test(file)) return;
    if (!/^(README\.md$|notes\/.*\.md$|blog\/(posts\.json$|theme\/|figures\/|flags\/))/.test(file)
        && !site.markdownBySource.has(file) && !site.assetCopies.has(file)) return;
    pending.add(file);
    clearTimeout(timer);
    timer = setTimeout(() => {
      const files = [...pending];
      pending.clear();
      queue = queue.then(() => refresh(files)).then(target => {
        if (target) for (const client of clients) client.write(`data: ${target}\n\n`);
      }).catch(console.error);
    }, 50);
  });
}
