# Figures

Each figure is one HTML file. To add one, put it here, list it under `figures` in the post's `posts.json` entry, and place `<!-- figure: name -->` in the note.

## Rules

- Draw the one point its paragraph makes. Leave out anything the paragraph does not say.
- Every mark is a real thing at its true count or scale. Use measured data only when the text is about it.
- Names and values sit on the drawing. No title, frame, legend box or controls, and no text the post already says.
- Blue is the base color. A second hue is for a real comparison, amber for the one thing that costs, gray for context. Only `tpu-devices` uses all eight hues, because there the color links the rows.
- Pointing at a figure reads a value or brings one row forward. It never changes the example in the text. The one exception is the pause in `bench-itl-tpot`.
- Numbers switch at once and never count up. Figures never scroll.
- No middle dots, no semicolons and no needless commas in any label.

## Kit

- `folio.css`: colors, type sizes and base styles, matched to `theme/style.css`
- `folio.js`: element builders, `mount` (puts the drawing on the page and reports its height), `onWidth` and `entrance`
- `rows.js`: `rows()`, for figures with names on the left and everything else on one horizontal scale
- `lines.js`: `lines()`, the one line chart. A chart only brings its data, colors and words
- `bench-data.js` and `bench-percentiles.js`: the Ironwood sweep, and the chart that `bench-tpot` and `bench-sweep` share

This kit is a small cut of Folio and lives only here. Folio's `npm run export` replaces all of `figures/kit/`, so do not export over it. Bring a new figure in by hand instead.
