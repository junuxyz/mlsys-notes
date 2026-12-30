# mlsys-notes blog

A static site built from the Markdown in this repository. The Markdown files are never changed.

## Run

Needs Node.js 22.12 or newer. Run from the repository root or `blog/`.

```sh
npm run dev      # http://127.0.0.1:4321, or PORT=4500 npm run dev
npm run build    # writes blog/dist/, ready for any static host
```

The dev server renders pages on demand and reloads the page you are reading when its note is saved. Restart it after changing `build.mjs`, `code-blocks.mjs` or `serve.mjs`.

## Publish

Every push to `main` that touches the notes, the blog or the README runs `.github/workflows/blog.yml`, which builds the site and deploys it to https://junupark.xyz/mlsys-notes/. Links are relative, so the same build works at any path.

1. Write a nonempty `.md` file under `notes/`. The dev server shows it, labeled **Unpublished**.
2. Link it from the repository README. Only linked notes are in the build.
3. Add an entry to `posts.json` to choose its URL, title, topic, `date` or `thumbnail` (the picture in link previews), or to use figures and flag cards. `"unpublished": true` keeps a linked note out. After changing a `slug`, list the old one in `"aliases"` so its address forwards to the new one.

Posts are listed newest first. Without a `date`, the date is the commit that added the note, so the build needs the full Git history. The home page introduction and the About page come from the repository README. `site.json` holds the site title and addresses. The Actions variable `GOATCOUNTER_SITE` turns on visit counts.

## Write

| In the note | On the page |
|---|---|
| `![what it shows\|640](file.png)` | An image 640 px wide. The width is optional. |
| A line of italics right below an image | Its caption |
| `> [!NOTE]` or `> **Note: Title**` | A callout. Tip, Important, Warning and Caution work too. |
| `Source: [file.py](url)` next to a code block | The link in the block's title bar |
| `<!-- figure: name -->` | A figure listed under `figures` in `posts.json` |
| `<!-- timeline: Load (03:16:49–03:16:58) \| ... -->` ... `<!-- /timeline -->` | A time bar beside the steps it wraps, one label per heading |
| `<button data-plot="bench-tpot" data-point="8k1k 32 P99">` | A number that points at a run in a line chart |

Obsidian image embeds, heading links and `$math$` work. Links to other notes become links between posts. A missing image becomes a label, and the build prints a warning. HTML in a note is kept as it is.

## Files

- `build.mjs`: finds the notes, renders the Markdown and holds the page templates
- `serve.mjs`: the dev server
- `code-blocks.mjs` and `theme/code.js`: code blocks and the cards that explain command flags. The guide is [`design/code-blocks.md`](design/code-blocks.md), shown live at `/design-code-blocks.html` on the dev server
- `flags/`: the explanations of command flags. A post uses one with `"flags": "flags/<tool>.json"` in `posts.json`
- `theme/style.css`: the whole look
- `theme/figure.js` and `theme/timeline.js`: figure heights and the timeline
- `figures/`: one HTML file per figure on the shared code in `figures/kit/`. The rules are in [`figures/DESIGN.md`](figures/DESIGN.md)
- `THIRD_PARTY_NOTICES.md`: the licenses of the base theme and the fonts
