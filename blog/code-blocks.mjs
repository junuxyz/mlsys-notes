// Code blocks: highlighting, the window markup and flag explanations.
// The rules and live examples are in design/code-blocks.md. Styles are in theme/style.css,
// behaviour (copy and the flag card) in theme/code.js.
import { createHighlighter, bundledLanguages, bundledThemes } from 'shiki';

const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// Shiki (VS Code TextMate grammars) with the github-light theme, rendered at build time.
// github-light leaves Python calls like x.view(...) uncolored (the grammar tags them
// meta.function-call.generic, which the theme skips), so color them GitHub's function purple.
const THEME = 'github-light-calls';
const light = (await bundledThemes['github-light']()).default;
const theme = { ...light, name: THEME, tokenColors: [...light.tokenColors, { scope: ['meta.function-call.generic'], settings: { foreground: '#6F42C1' } }] };
const LANGS = ['python', 'bash', 'sh', 'zsh', 'fish', 'console', 'c', 'cpp', 'cuda', 'json', 'yaml', 'toml', 'ssh-config', 'diff', 'rust', 'go', 'javascript', 'typescript'].filter(l => l in bundledLanguages);
const ALIAS = { sshconfig: 'ssh-config' };
const COMMANDS = new Set(['bash', 'sh', 'zsh', 'fish', 'console']);
const shiki = await createHighlighter({ themes: [theme], langs: LANGS });

const COPY_ICON = '<svg class="icon-copy" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M0 6.75C0 5.784.784 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z"/><path fill="currentColor" d="M5 1.75C5 .784 5.784 0 6.75 0h7.5C15.216 0 16 .784 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z"/></svg>';
const CHECK_ICON = '<svg class="icon-check" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.75.75 0 0 1 1.06-1.06L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z"/></svg>';

const FLAG = /(--[a-z][\w-]*(?:\.\w+)*)/g;
const flagId = name => `flag-help${name.replace(/^-/, '')}`;
const trigger = (name, tabindex) => `<span class="code-flag" role="button" tabindex="${tabindex}" aria-describedby="${flagId(name)}">${name}</span>`;

// notes: { flags, seen, unexplained }, the post's explanations and the sets that record which flags were met.
function highlight(text, language, { flags, seen, unexplained }) {
  const lang = ALIAS[language] || language;
  if (!shiki.getLoadedLanguages().includes(lang)) return text.split('\n').map(escape);
  // One Tab stop per block. Arrow keys move between its flags (theme/code.js).
  let first = true;
  const content = token => {
    if (!flags || !COMMANDS.has(language) || token.content.startsWith('#')) return escape(token.content);
    // Bash highlighting can leave several flags inside one string or array token.
    return token.content.split(FLAG).map((part, i) => {
      if (i % 2 === 0) return escape(part);
      if (!Object.hasOwn(flags, part)) { unexplained.add(part); return escape(part); }
      seen.add(part);
      const html = trigger(part, first ? 0 : -1);
      first = false;
      return html;
    }).join('');
  };
  return shiki.codeToTokens(text, { lang, theme: THEME }).tokens.map(line => line.map(token => {
    const style = [`color:${token.color}`];
    if (token.fontStyle & 1) style.push('font-style:italic');
    if (token.fontStyle & 2) style.push('font-weight:600');
    return `<span style="${style.join(';')}">${content(token)}</span>`;
  }).join(''));
}

// <!--code-src--> is where build.mjs puts a "Source: ..." paragraph next to the block.
export function renderCodeBlock(text, info, notes) {
  const language = (info || '').split(/\s/)[0];
  const lines = highlight(text.replace(/\n$/, ''), language, notes);
  const gutter = lines.map((_, i) => i + 1).join('\n');
  const bar = `<div class="code-bar"><span class="code-dots" aria-hidden="true"><span class="code-dot"></span><span class="code-dot"></span><span class="code-dot"></span></span><!--code-src--><button class="code-copy" type="button" aria-label="Copy code" title="Copy code">${COPY_ICON}${CHECK_ICON}</button></div>`;
  return `<div class="code-window">${bar}<div class="code-body"><pre class="code-gutter" aria-hidden="true">${gutter}</pre><pre><code class="language-${escape(language)}">${lines.join('\n')}</code></pre></div></div>`;
}

// Flags named in the prose get the same card. Links and headings already have a job, so they are left alone.
export function markInlineFlags(html, flags, seen) {
  return html.replace(/<(a|h[1-6]|pre)\b[\s\S]*?<\/\1>|<code>([^<]*--[^<]*)<\/code>/g, (whole, tag, code) => tag ? whole
    : `<code>${code.split(FLAG).map((part, i) => {
      if (i % 2 === 0 || !Object.hasOwn(flags, part)) return part;
      seen.add(part);
      return trigger(part, 0);
    }).join('')}</code>`);
}

// The explanations sit once per page in a hidden list. Screen readers read them through aria-describedby
// and the card copies them from here.
export function flagNotes(flags, seen, inline) {
  if (!seen.size) return '';
  const notes = [...seen].sort().map(name => `<div id="${flagId(name)}"><p>${inline(flags[name])}</p></div>`);
  return `<div hidden>${notes.join('')}</div>`;
}
