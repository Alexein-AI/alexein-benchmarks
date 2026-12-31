# 2. The README's tables and charts are generated from the results

Status: accepted. Written down on 2026-12-31 from comments in the code.

## Context

The README shows scores, commands and charts, and numbers copied by hand drift from the results they came from. GitHub gives a table a narrow column and shows an image on a light or a dark page.

## Decision

Scripts write the table and draw the charts from the committed results. Commands are links from the table to each benchmark's own heading, and generation fails when that heading is missing. Charts are drawn once for GitHub's light page and once for its dark one, at the width of the README's column, and text is measured in a wide face so that it still fits where the chosen face is missing.

## Where it applies

### `scripts/readme_charts.py`

- `@dataclass(frozen=True)`: --- Colour. GitHub's two page colours, and the site's chart tones mixed against each (in OKLab, as alexein.ai mixes them): other 24% ink, ghost 13% with a 30% edge, track 5%, notch 11%.
- `W = 880`: every chart's width: about the README's column on github.com
- `TIMES = chr(0xD7)`: the multiplication sign, which a linter reads as a stray "x"
- `holds(len(h.title) * 21 * 0.62 <= W - 2 * P, f"the title fits: {h.title}")`: Checked in a wide face (Verdana's letters run about 0.62em), not the one it's set in.

### `scripts/readme_table.py`

- `lines = [`: A benchmark and what it scores share a cell, and the commands, too wide for GitHub's column, are a link to the benchmark's own heading, where they are written out in full.
- `missing = [b.title for b in boards() if f"\n### {heading(b.title)}\n" not in text]`: Each row's command links to its benchmark's heading, so the heading must be there.
