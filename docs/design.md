# Design notes

One look for both apps: the model bake-off (this repo) and the dispute triage dashboard. It should read as a calm internal tool: slate text, white cards, one blue accent, and green, amber and red only when a number means good, careful or bad.

The values below are the single source of truth. In this repo they live in `src/bakeoff/ui/theme.py` and `.streamlit/config.toml`, and a test checks that this page and those files agree.

## Colors

| Role | Name in code | Hex | Use |
|---|---|---|---|
| Ink | `ink` | #0F172A | Main text, headings, big numbers |
| Ink muted | `ink_muted` | #475569 | Secondary text, axis labels, table captions |
| Ink faint | `ink_faint` | #94A3B8 | Captions, the quiet series in a chart |
| Line | `line` | #E2E8F0 | Card borders, grid lines, dividers |
| Canvas | `canvas` | #F8FAFC | Page background |
| Surface | `surface` | #FFFFFF | Cards, tables, charts |
| Accent | `accent` | #2563EB | The one accent: the recommended model, links, primary buttons, the holdout series |
| Accent soft | `accent_soft` | #DBEAFE | Winner row, chips, the p95 bar |
| Success | `success` | #15803D | Correct answers, good news |
| Success soft | `success_soft` | #DCFCE7 | Background for a correct cell |
| Warn | `warn` | #B45309 | Mock data, close calls, things to double check |
| Warn soft | `warn_soft` | #FEF3C7 | Background for warnings |
| Danger | `danger` | #B91C1C | Wrong answers, failures |
| Danger soft | `danger_soft` | #FEE2E2 | Background for a wrong cell |

Rules:

- Use the accent for one thing per view: the answer you want people to look at.
- Success, warn and danger are for meaning only. Do not use them to decorate.
- Text on a soft background uses the strong version of the same color.
- Charts use two series colors at most: the quiet slate `ink_faint` for the first series and the accent for the second. The winner in a scatter is the accent, everything else is `ink_faint`.

## Fonts

- Text: the system font stack `-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, 'Helvetica Neue', Arial, sans-serif`. Nothing is downloaded, so it works offline and looks native on a Mac.
- Code and numbers in code blocks: `ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace`.
- Numbers in cards and tables use tabular figures (`font-variant-numeric: tabular-nums`) so columns line up.

| Element | Size | Weight |
|---|---|---|
| Page title | 1.6rem | 650 |
| Section title | 1rem | 650 |
| KPI value | 1.55rem | 650 |
| KPI label | 0.72rem, uppercase, letter spacing 0.06em | 600 |
| Body | 0.92rem to 1rem | 400 |
| Caption | 0.78rem to 0.85rem | 400 |

## Shape and spacing

- Cards: white surface, 1px `line` border, 10px radius, no shadow.
- Inputs and buttons: 8px radius. Primary buttons use the accent, secondary buttons use a `line` border.
- Page width: up to 1240px, wide layout, no sidebar.
- One section title above each block, with a one line grey explanation under it when it helps.
- No emoji, no logos, no decorative icons. Plain words.

## Page layout (bake-off app)

1. Header: title, one line about the task, small chips for Region, number of models and cases, and a warn chip for mock data.
2. Four KPI cards: recommended model, accuracy, cost per 1,000 cases, median latency.
3. Recommendation line (one sentence, from the scoring code).
4. Leaderboard table with the winner row tinted with `accent_soft`.
5. Charts: accuracy against cost with latency as bubble size, and latency bars (p50 over p95).
6. Original against holdout accuracy per model.
7. Case explorer: a matrix of every case and each model's answer (green correct, red wrong), then a drill down for one case with the expected answer.

## Matching the triage dashboard

The triage dashboard draws Plotly charts. Use these values so the two apps look alike:

```python
INK, MUTED, FAINT, LINE = "#0F172A", "#475569", "#94A3B8", "#E2E8F0"
CANVAS, SURFACE, ACCENT = "#F8FAFC", "#FFFFFF", "#2563EB"
GOOD, WARN, BAD = "#15803D", "#B45309", "#B91C1C"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, 'Helvetica Neue', Arial, sans-serif"

layout = dict(
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    font=dict(family=FONT, color=MUTED, size=12),
    title=dict(font=dict(color=INK, size=15)),
    xaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False),
    yaxis=dict(gridcolor=LINE, linecolor=LINE, zeroline=False),
    colorway=[ACCENT, FAINT, MUTED, GOOD, WARN, BAD],
    margin=dict(l=48, r=24, t=48, b=40),
)
```

For a decision breakdown use the accent for the main bar and `ink_faint` for the rest. Use success, warn and danger only when the bar means agree, check, or disagree.

## Streamlit theme

`.streamlit/config.toml` sets the base theme (primary color, background, text color, font) and turns off usage stats. The rest of the look (cards, tabs, tables, spacing) is the CSS in `src/bakeoff/ui/theme.py`, which the app injects once at the top of the page.
