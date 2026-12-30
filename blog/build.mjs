import { readFile, writeFile, mkdir, rm, cp, stat, readdir } from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { closeSync, existsSync, openSync, readSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Marked } from 'marked';
import markedKatex from 'marked-katex-extension';
import katex from 'katex';
import { renderCodeBlock, markInlineFlags, flagNotes } from './code-blocks.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
const repo = path.dirname(root);
const out = path.join(root, 'dist');
const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

const site = JSON.parse(await readFile(path.join(root, 'site.json'), 'utf8'));
const sourceURL = `${site.repositoryUrl}/blob/${site.sourceBranch}`;
// Readable topic names for notes that take their topic from their folder.
const FOLDER_TOPICS = { accelerators: 'Hardware', distributed: 'Distributed', 'inference-engine': 'Inference' };
const goatCounterSite = process.env.GOATCOUNTER_SITE?.trim();
if (goatCounterSite && !/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(goatCounterSite)) {
  throw new Error('GOATCOUNTER_SITE must be the account name from <account>.goatcounter.com, without the domain.');
}
const analyticsScript = goatCounterSite
  ? `<script data-goatcounter="https://${goatCounterSite}.goatcounter.com/count" async src="https://gc.zgo.at/count.js"></script>`
  : '';
const script = name => `<script src="theme/${name}.js"></script>`;
// Read only the PNG signature and IHDR dimensions, even for large screenshots.
function pngDimensions(file) {
  const header = Buffer.alloc(24);
  const fd = openSync(file, 'r');
  try {
    if (readSync(fd, header) !== 24 || header.toString('ascii', 1, 4) !== 'PNG') return '';
    return ` width="${header.readUInt32BE(16)}" height="${header.readUInt32BE(20)}"`;
  } finally {
    closeSync(fd);
  }
}

function shell(title, description, body, active = '', extra = '', thumbnail = '', styles = '') {
  const imageTags = thumbnail
    ? `<meta property="og:image" content="${escape(thumbnail)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="${escape(thumbnail)}">`
    : '';
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" type="image/png" sizes="64x64" href="theme/favicon.png"><title>${escape(title === site.title ? site.title : `${title} | ${site.title}`)}</title><meta name="description" content="${escape(description)}"><meta property="og:title" content="${escape(title)}"><meta property="og:description" content="${escape(description)}"><meta property="og:type" content="${active === 'article' ? 'article' : 'website'}">${imageTags}<link rel="preload" href="theme/fonts/figtree-latin.woff2" as="font" type="font/woff2" crossorigin>${/\p{Script=Hangul}/u.test(body + extra) ? '<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css">' : ''}${body.includes('class="katex') ? '<link rel="stylesheet" href="theme/katex/katex.min.css">' : ''}<link rel="stylesheet" href="theme/style.css">${styles}${analyticsScript}</head>
<body><a class="skip" href="#main">Skip to content</a><header class="site-header" role="banner"><div class="wrapper"><a class="site-title" rel="author" href="index.html">${escape(site.title)}</a><a class="site-github" href="${escape(site.repositoryUrl)}" aria-label="View ${escape(site.title)} on GitHub" title="View on GitHub"><svg aria-hidden="true" focusable="false" fill="currentColor" xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 16 16"><path d="M6.766 11.328c-2.063-.25-3.516-1.734-3.516-3.656 0-.781.281-1.625.75-2.188-.203-.515-.172-1.609.063-2.062.625-.078 1.468.25 1.968.703.594-.187 1.219-.281 1.985-.281.765 0 1.39.094 1.953.265.484-.437 1.344-.765 1.969-.687.218.422.25 1.515.046 2.047.5.593.766 1.39.766 2.203 0 1.922-1.453 3.375-3.547 3.64.531.344.89 1.094.89 1.954v1.625c0 .468.391.734.86.547C13.781 14.359 16 11.53 16 8.03 16 3.61 12.406 0 7.984 0 3.563 0 0 3.61 0 8.031a7.88 7.88 0 0 0 5.172 7.422c.422.156.828-.125.828-.547v-1.25c-.219.094-.5.156-.75.156-1.031 0-1.64-.562-2.078-1.609-.172-.422-.36-.672-.719-.719-.187-.015-.25-.093-.25-.187 0-.188.313-.328.625-.328.453 0 .844.281 1.25.86.313.452.64.655 1.031.655s.641-.14 1-.5c.266-.265.47-.5.657-.656"/></svg></a></div></header><main id="main" class="page-content" aria-label="Content"><div class="wrapper">${body}</div></main>${extra}</body></html>`;
}

export async function createSite({ dev = false } = {}) {
  // Embed the cover in the first response. Keep the standalone preview and its palette as the source.
  const cover = await readFile(path.join(root, 'figures/bench-cover.html'), 'utf8');
  const folio = await readFile(path.join(root, 'figures/kit/folio.css'), 'utf8');
  const palette = folio.match(/--d[0-7]:[^;]+;/g).join('');
  const coverStyle = cover.match(/<style data-cover>([\s\S]*?)<\/style>/)[1];
  const coverBody = cover.match(/<body>([\s\S]*?)<\/body>/)[1];
  const coverCSS = `<style>.bench-cover{${palette}}${coverStyle}</style>`;
  const configuredPosts = JSON.parse(await readFile(path.join(root, 'posts.json'), 'utf8'));
  const readme = await readFile(path.join(repo, 'README.md'), 'utf8');
  const readmeBody = readme.replace(/^# [^\n]+\n+/, '');
  const readmeIntro = readmeBody.split(/^## /m)[0].trim();
  const readmeTitleLinks = new Map([...readme.matchAll(/\[([^\]]+)\]\(([^)]+)\)/g)].map(([, title, source]) => [/^[a-z][a-z\d+.-]*:|^\/\//i.test(source) ? source : path.posix.normalize(source), title]));
  const configured = new Map(configuredPosts.map(post => [post.source, post]));
  const published = new Set([...readmeTitleLinks.keys()].filter(source => source.startsWith('notes/') && source.endsWith('.md') && !configured.get(source)?.unpublished));
  // A build holds only the published notes. The dev server also shows every other note, labeled Unpublished.
  const drafts = dev ? (await readdir(path.join(repo, 'notes'), { recursive: true, withFileTypes: true }))
    .filter(entry => entry.isFile() && entry.name.endsWith('.md'))
    .map(entry => path.relative(repo, path.join(entry.parentPath, entry.name)).split(path.sep).join('/'))
    .sort() : [];
  const markdownBySource = new Map();
  const posts = [];
  const usedSlugs = new Set();
  const titleReader = new Marked();
  for (const source of new Set([...published, ...drafts])) {
    const file = path.resolve(repo, source);
    if (!file.startsWith(repo + path.sep) || !(await stat(file).catch(() => null))?.isFile()) continue;
    const markdown = await readFile(file, 'utf8');
    if (!markdown.trim()) continue;
    markdownBySource.set(source, markdown);
    const post = { ...configured.get(source), source, unpublished: !published.has(source) };
    const first = titleReader.lexer(markdown).find(token => token.type !== 'space');
    post.title ||= readmeTitleLinks.get(source) || (first?.type === 'heading' && first.depth === 1 ? first.text : path.basename(source, '.md'));
    post.slug ||= source.replace(/\.md$/, '').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-|-$/g, '').toLowerCase();
    if (usedSlugs.has(post.slug)) throw new Error(`Duplicate article URL: ${post.slug}`);
    usedSlugs.add(post.slug);
    const folder = path.dirname(source).split('/').at(-1);
    post.topic ||= path.dirname(source) === 'notes' ? 'Notes' : FOLDER_TOPICS[folder] || folder.replace(/-/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
    if (!post.unpublished) {
      post.date ||= execFileSync('git', ['log', '--follow', '--diff-filter=A', '--format=%aI', '--', source], { cwd: repo, encoding: 'utf8' }).trim().split('\n').at(-1);
      if (dev) post.date ||= new Date().toISOString();
      if (!post.date || Number.isNaN(Date.parse(post.date))) throw new Error(`${source}: set a valid date in blog/posts.json or commit the note first`);
    }
    posts.push(post);
  }
  // Newest first, then the drafts.
  posts.sort((a, b) => a.unpublished - b.unpublished || (Date.parse(b.date) || 0) - (Date.parse(a.date) || 0) || a.slug.localeCompare(b.slug));
  // The code block guide is rendered by the same code it documents. Dev server only, and never listed.
  if (dev) {
    const guide = { source: 'blog/design/code-blocks.md', slug: 'design-code-blocks', title: 'Code blocks', topic: 'Design system', flags: 'flags/vllm-torchtpu.json', guide: true };
    markdownBySource.set(guide.source, await readFile(path.join(repo, guide.source), 'utf8'));
    posts.push(guide);
  }
  const listed = posts.filter(post => !post.guide);
  // "flags" in posts.json names the file that explains the command options in that post.
  const flagFiles = new Map();
  for (const file of new Set(posts.map(post => post.flags).filter(Boolean))) flagFiles.set(file, JSON.parse(await readFile(path.join(root, file), 'utf8')));
  const readmeRenderer = new Marked();
  const renderReadme = markdown => readmeRenderer.parse(markdown).replace(/href="([^"#]+)"/g, (_, href) => {
    if (/^[a-z][a-z\d+.-]*:|^\/\//i.test(href)) return `href="${href}"`;
    const post = posts.find(p => p.source === href);
    return `href="${post ? `${post.slug}.html` : `${sourceURL}/${href}`}"`;
  });
  const introHTML = renderReadme(readmeIntro);
  const aboutHTML = renderReadme(readmeBody);

  const assetCopies = new Set();
  const figureCopies = new Map();
  const missing = new Set();
  function localURL(value, source, image = false) {
    if (/^(?:[a-z][a-z\d+.-]*:|#|\/\/)/i.test(value)) return value;
    const [, file, suffix = ''] = value.match(/^([^#?]*)(.*)$/);
    const target = file.startsWith('/') ? path.resolve(repo, `.${decodeURI(file)}`) : path.resolve(repo, path.dirname(source), decodeURI(file));
    if (!target.startsWith(repo + path.sep)) return value;
    const relative = path.relative(repo, target).split(path.sep).join('/');
    const post = posts.find(p => p.source === relative);
    if (post) return `${post.slug}.html${suffix}`;
    if (image || /\.(png|jpe?g|gif|svg|webp|pdf|avif)$/i.test(file)) {
      assetCopies.add(relative);
      return `assets/${relative.split('/').map(encodeURIComponent).join('/')}${suffix}`;
    }
    return `${sourceURL}/${relative.split('/').map(encodeURIComponent).join('/')}${suffix}`;
  }
  // <!-- figure: name -->    a figure from the post's "figures" in posts.json, inline and as tall as its drawing
  // <!-- timeline: label (from–to) | label (from–to) ... --> ... <!-- /timeline -->
  //                          a time bar beside the steps it wraps, one label per heading (theme/timeline.js)
  function figureMarkup(html, post) {
    html = html.replace(/<!--\s*timeline:\s*([^>]*?)\s*-->([\s\S]*?)<!--\s*\/timeline\s*-->/g, (_, labels, inner) =>
      `<div class="tl" data-labels="${escape(labels)}"><div class="tl-body">${inner}</div></div>`);
    const src = name => {
      if (!post.figures?.[name]) throw new Error(`${post.source}: unknown figure "${name}"`);
      figureCopies.set(name, post.figures[name]);
      return `figures/${name}.html`;
    };
    return html.replace(/<!--\s*figure:\s*([\w-]+)[^>]*-->/g, (_, name) => {
      const url = src(name);
      if (name === 'bench-cover') return `<figure class="viz-figure">${coverBody}</figure>`;
      return `<figure class="viz-figure"><iframe class="viz-auto" scrolling="no" src="${url}" title="${escape(name)} diagram" loading="lazy"></iframe></figure>`;
    });
  }
  function renderPost(post) {
    let markdown = markdownBySource.get(post.source);
    markdown = markdown.replace(/^# [^\n]+\n+/, '');
    const headings = [];
    const flags = flagFiles.get(post.flags), seenFlags = new Set(), unexplained = new Set();
    const ids = new Map();
    const marked = new Marked();
    const mathExtension = markedKatex({ throwOnError: false, nonStandard: true });
    // Let display math interrupt a paragraph, including inside blockquotes.
    mathExtension.extensions.find(extension => extension.name === 'blockKatex').start = src => src.match(/^\$\$[ \t]*\n/m)?.index;
    marked.use(mathExtension);
    marked.use({ extensions: [{
      name: 'wikiReference', level: 'inline',
      start: src => src.search(/!\[\[|\[\[#/),
      tokenizer(src) {
        const match = src.match(/^(!?)\[\[([^\]\n]+)\]\]/);
        if (!match || (!match[1] && !match[2].startsWith('#'))) return;
        return { type: 'wikiReference', raw: match[0], image: !!match[1], target: match[2] };
      },
      renderer(token) {
        const [target, alias] = token.target.split('|');
        if (!token.image) {
          const label = target.slice(1);
          const id = label.toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-');
          return `<a href="#${id}">${escape(alias || label)}</a>`;
        }
        const file = existsSync(path.join(repo, target)) ? path.join(repo, target) : path.resolve(repo, path.dirname(post.source), target);
        const relative = path.relative(path.join(repo, path.dirname(post.source)), file).split(path.sep).join('/');
        return `<img src="${escape(relative)}" alt="${escape(target)}${/^\d+$/.test(alias || '') ? `|${alias}` : ''}">`;
      }
    }] });
    marked.use({ renderer: {
      heading({ tokens, depth }) {
        const text = this.parser.parseInline(tokens);
        const plain = text.replace(/<[^>]+>/g, '').replace(/&(#x[0-9a-f]+|#\d+|amp|quot|apos|lt|gt);/gi, (_, entity) => entity[0] === '#' ? String.fromCodePoint(entity[1].toLowerCase() === 'x' ? parseInt(entity.slice(2), 16) : Number(entity.slice(1))) : ({amp:'&',quot:'"',apos:"'",lt:'<',gt:'>'})[entity.toLowerCase()]);
        const base = plain.toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'section';
        const count = ids.get(base) || 0;
        ids.set(base, count + 1);
        const id = base + (count ? `-${count}` : '');
        // The contents list shows only ## sections.
        if (depth === 2) headings.push({ text: plain, id });
        return `<h${depth} id="${id}">${text}<a class="heading-anchor" href="#${id}" aria-label="Link to ${escape(plain)}">#</a></h${depth}>`;
      },
      blockquote({ text, tokens }) {
        const marker = text.match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]+([^\n]*))?[ \t]*(?:\n|$)/i)
          || text.match(/^\*\*(Note|Tip|Important|Warning|Caution)(?::[ \t]*([^\n]*?))?\*\*[ \t]*(?:\n|$)/i);
        if (!marker) return `<blockquote>${this.parser.parse(tokens)}</blockquote>`;
        const label = marker[1][0].toUpperCase() + marker[1].slice(1).toLowerCase();
        const title = marker[2] ? `<span class="note-title">${marked.parseInline(marker[2])}</span>` : '';
        const body = marked.parse(text.slice(marker[0].length).trim());
        return `<aside class="note-callout" role="note" aria-label="${label}"><div class="note-header"><span class="note-label">${label}</span>${title}</div><div class="note-body">${body}</div></aside>`;
      },
      code({ text, lang }) {
        if (lang === 'math') return `<div class="math-block">${katex.renderToString(text, { displayMode: true, throwOnError: false })}</div>`;
        return renderCodeBlock(text, lang, { flags, seen: seenFlags, unexplained });
      }
    }});
    let html = marked.parse(markdown);
    html = html.replace(/\b(src|href)="([^"]+)"/g, (_, attr, url) => `${attr}="${escape(localURL(url.replace(/&amp;/g, '&'), post.source, attr === 'src'))}"`);
    // An image on its own line takes a width the way Obsidian writes it, ![what it shows|640](file.png) or ![[file.png|640]],
    // and a line of italics right below it is its caption. An image with neither stays as it was.
    html = html.replace(/<p>(<img [^>]*?>)<\/p>(?:\s*<p><em>((?:(?!<\/em>|<\/p>)[\s\S])*)<\/em><\/p>)?/g, (all, img, caption) => {
      const width = img.match(/\balt="[^"]*\|(\d+)"/)?.[1];
      if (!width && !caption) return all;
      return `<figure class="shot"${width ? ` style="--shot:${width}px"` : ''}>${img.replace(/(\balt="[^"]*)\|\d+"/, '$1"')}${caption ? `<figcaption>${caption}</figcaption>` : ''}</figure>`;
    });
    // "Source: ..." paragraphs move into the title bar of the code block they cite.
    // A Source line right before a code block belongs to it (vLLM notes); otherwise one right after it (DFlash note).
    const srcSpan = src => `<span class="code-source">${src.trim().replace(/\.$/, '')}</span>`;
    html = html.replace(/<p>Source:\s*((?:(?!<\/p>)[\s\S])*)<\/p>\s*(<div class="code-window"(?:(?!<!--code-src-->)[\s\S])*)<!--code-src-->/g, (_, src, win) => win + srcSpan(src));
    html = html.replace(/(<div class="code-window"(?:(?!<div class="code-window")[\s\S])*?)<!--code-src-->((?:(?!<div class="code-window")[\s\S])*?<\/code><\/pre><\/div><\/div>)\s*<p>Source:\s*((?:(?!<\/p>)[\s\S])*)<\/p>/g, (_, head, tail, src) => head + srcSpan(src) + tail);
    html = html.replaceAll('<!--code-src-->', '');
    if (flags) html = markInlineFlags(html, flags, seenFlags);
    if (flags && unexplained.size) console.warn(`${post.source}: no explanation in blog/${post.flags} for ${[...unexplained].join(', ')}`);
    html = html.replace(/<img\b[^>]*>/g, tag => {
      const src = tag.match(/\bsrc="([^"]+)"/)?.[1];
      if (!src?.startsWith('assets/')) return tag;
      const asset = decodeURI(src.slice('assets/'.length));
      const file = path.join(repo, asset);
      if (existsSync(file)) {
        if (!/\.png$/i.test(asset) || /\s(?:width|height|style)=/.test(tag)) return tag;
        const lazy = post.figures?.['bench-cover'] && !tag.includes('loading=') ? ' loading="lazy"' : '';
        return tag.replace('<img', `<img${pngDimensions(file)}${lazy}`);
      }
      missing.add(asset);
      const alt = tag.match(/\balt="([^"]*)"/)?.[1] || escape(path.basename(asset));
      return `<span class="missing-image">${alt} <small>(image missing from source)</small></span>`;
    });
    html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>$1</table></div>');
    const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]));
    html = html.replace(/href="#([^"]+)"/g, (attribute, id) => {
      if (htmlIds.has(id)) return attribute;
      const matches = [...htmlIds].filter(candidate => candidate.startsWith(`${id}-`));
      return matches.length === 1 ? `href="#${matches[0]}"` : attribute;
    });
    html = html.replace(/<a\b([^>]*?)href="(\.\.\/[^"#]+)"([^>]*)>/g, (_, before, href, after) => `<a${before}aria-disabled="true" title="Linked file is outside this repository"${after}>`);
    const at = Math.max(0, listed.indexOf(post));
    const next = listed[(at + 1) % listed.length];
    const tocItems = headings.map(({ id, text }) => `<li><a href="#${id}">${escape(text)}</a></li>`);
    const toc = tocItems.length ? `<h2 id="table-of-contents">Table of contents</h2><ul class="post-toc">${tocItems.join('')}</ul>` : '';
    const firstHeading = html.search(/<h[1-6] /);
    html = firstHeading >= 0 ? html.slice(0, firstHeading) + toc + html.slice(firstHeading) : html;
    html = figureMarkup(html, post);
    const previous = listed[(at + listed.length - 1) % listed.length];
    let thumbnail = '';
    if (post.thumbnail && existsSync(path.join(repo, post.thumbnail))) {
      assetCopies.add(post.thumbnail);
      thumbnail = new URL(`assets/${post.thumbnail.split('/').map(encodeURIComponent).join('/')}`, site.baseUrl).href;
    } else if (post.thumbnail) console.warn(`${post.source}: no file for the thumbnail ${post.thumbnail}`);
    const body = `<article class="post h-entry"><header class="post-header">${post.topic ? `<span class="post-topic">${escape(post.topic)}</span>` : ''}<h1 class="post-title p-name">${escape(post.title)}</h1>${post.unpublished && !post.guide ? '<span class="publication-status">Unpublished</span>' : ''}</header><div class="post-content e-content">${html}</div><div class="post_navi"><a class="post_navi-item nav_prev" href="${previous.slug}.html"><div class="post_navi-label">Previous post</div><div>${escape(previous.title)}</div></a><a class="post_navi-item nav_next" href="${next.slug}.html"><div class="post_navi-label">Next post</div><div>${escape(next.title)}</div></a></div></article>`;
    return shell(post.title, post.title, body, 'article', flagNotes(flags, seenFlags, text => marked.parseInline(text)) + (html.includes('viz-auto') ? script('figure') : '') + (/code-window|code-flag/.test(html) ? script('code') : '') + (html.includes('class="tl"') ? script('timeline') : ''), thumbnail,
      html.includes('class="bench-cover"') ? coverCSS : '');
  }
  const pages = new Map(posts.map(post => [`${post.slug}.html`, () => renderPost(post)]));
  // Home page: one row per post with a pastel topic chip. A topic keeps its colour because the colour comes from its name.
  const CHIP_COLORS = [['#efeafd', '#5b46b8'], ['#e6f4ef', '#2f7a5f'], ['#fdeee6', '#a2532a'], ['#e8f0fb', '#3b62a8'], ['#fbe9f1', '#a23c6e'], ['#f3f1e4', '#7a6a1f']];
  const chipStyle = topic => { let h = 0; for (const c of topic) h = (h * 31 + c.codePointAt(0)) >>> 0; const [bg, fg] = CHIP_COLORS[h % CHIP_COLORS.length]; return `--chip-bg:${bg};--chip-fg:${fg}`; };
  const shortDate = post => { const d = new Date(post.date.slice(0, 10)); const sameYear = d.getUTCFullYear() === new Date().getUTCFullYear(); return new Intl.DateTimeFormat('en-GB', sameYear ? { month: 'short', day: 'numeric', timeZone: 'UTC' } : { month: 'short', year: 'numeric', timeZone: 'UTC' }).format(d); };
  const dateLabel = post => new Intl.DateTimeFormat('en-GB', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' }).format(new Date(post.date.slice(0, 10)));
  const entries = listed.map(p => `<a class="home-post" href="${p.slug}.html"><span class="home-title">${escape(p.title)}</span>${p.topic ? `<span class="chip" style="${chipStyle(p.topic)}">${escape(p.topic)}</span>` : '<span></span>'}${p.date ? `<time datetime="${escape(p.date.slice(0, 10))}" title="${dateLabel(p)}">${shortDate(p)}</time>` : ''}</a>`).join('');
  pages.set('index.html', () => shell(site.title, readmeIntro.replace(/\n+/g, ' '), `<div class="home"><div class="home-intro">${introHTML}</div><nav class="home-list" aria-label="Posts">${entries}</nav></div>`));
  // The home page lists every post; archive.html only forwards old links there.
  pages.set('archive.html', () => `<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><link rel="icon" type="image/png" sizes="64x64" href="theme/favicon.png"><title>Redirecting</title><meta http-equiv="refresh" content="0; url=index.html"><link rel="canonical" href="index.html"><meta name="robots" content="noindex"></head><body><a href="index.html">All posts are on the home page</a></body></html>`);
  pages.set('about.html', () => shell('About', readmeIntro.replace(/\n+/g, ' '), `<article class="post"><header class="post-header"><h1 class="post-title">${escape(site.title)}</h1></header><div class="post-content">${aboutHTML}</div></article>`));
  return { pages, posts, markdownBySource, assetCopies, figureCopies, missing };
}

async function build() {
  const { pages, posts, assetCopies, figureCopies, missing } = await createSite();
  await rm(out, { recursive: true, force: true, maxRetries: 3 });
  await mkdir(path.join(out, 'assets'), { recursive: true });
  await cp(path.join(root, 'theme'), path.join(out, 'theme'), { recursive: true });
  await cp(path.join(root, 'THIRD_PARTY_NOTICES.md'), path.join(out, 'THIRD_PARTY_NOTICES.md'));
  await cp(path.join(root, 'node_modules/katex/dist'), path.join(out, 'theme/katex'), { recursive: true });
  for (const [name, render] of pages) await writeFile(path.join(out, name), render());
  for (const asset of assetCopies) {
    const source = path.join(repo, asset);
    if (!(await stat(source).catch(() => null))?.isFile()) { missing.add(asset); continue; }
    const destination = path.join(out, 'assets', asset);
    await mkdir(path.dirname(destination), { recursive: true });
    await cp(source, destination);
  }
  for (const [name, file] of figureCopies) {
    await mkdir(path.join(out, 'figures'), { recursive: true });
    await cp(path.resolve(root, file), path.join(out, 'figures', `${name}.html`));
  }
  await cp(path.join(root, 'figures/kit'), path.join(out, 'figures/kit'), { recursive: true });
  if (missing.size) console.warn(`Missing source images shown as labels:\n${[...missing].join('\n')}`);
  await writeFile(path.join(out, '.nojekyll'), '');
  console.log(`Built ${posts.length} notes and ${assetCopies.size} assets in ${out}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await build();
