"""Colors, fonts and the CSS for the app. docs/design.md lists the same values for the sister app."""

PALETTE = {
    "ink": "#0F172A",          # main text, headings
    "text": "#1E293B",         # body text
    "ink_muted": "#64748B",    # secondary text, axis labels
    "ink_faint": "#94A3B8",    # captions, the quiet series in charts
    "line": "#E2E8F0",         # borders and grid lines
    "line_strong": "#CBD5E1",  # inputs, the quiet bar behind a bar
    "canvas": "#F8FAFC",       # page background
    "surface": "#FFFFFF",      # cards and tables
    "accent": "#1D4ED8",       # the one accent color: winner, links, primary buttons
    "accent_soft": "#EFF6FF",  # accent tint for the winner row and chips
    "success": "#15803D",
    "success_soft": "#F0FDF4",
    "warn": "#B45309",
    "warn_soft": "#FFFBEB",
    "danger": "#B91C1C",
    "danger_soft": "#FEF2F2",
}

# System fonts only: nothing is downloaded, and the app looks native on Mac, Windows and Linux.
FONT_STACK = 'Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
MONO_STACK = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace'


def css():
    p = PALETTE
    return f"""
.stApp, .stApp *:not([data-testid="stIconMaterial"]):not(code):not(pre) {{ font-family: {FONT_STACK}; }}
.stApp {{ background: {p['canvas']}; color: {p['text']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
.block-container {{ max-width: 1320px; padding-top: 2.2rem; padding-bottom: 4rem; }}
code, pre, kbd {{ font-family: {MONO_STACK} !important; }}

.page-head {{ display: flex; flex-direction: column; gap: 0.35rem; margin-bottom: 1.1rem; }}
.page-title {{ font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.01em; line-height: 1.25;
              color: {p['ink']}; margin: 0; padding: 0; }}
.page-sub {{ font-size: 0.95rem; color: {p['ink_muted']}; margin: 0; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.3rem; }}
.chip {{ font-size: 0.75rem; padding: 0.15rem 0.6rem; border-radius: 999px; background: {p['surface']};
        border: 1px solid {p['line']}; color: {p['ink_muted']}; }}
.chip-accent {{ background: {p['accent_soft']}; border-color: {p['accent_soft']}; color: {p['accent']}; }}
.chip-warn {{ background: {p['warn_soft']}; border-color: {p['warn_soft']}; color: {p['warn']}; }}

.section {{ margin: 2rem 0 0.6rem 0; }}
.section-title {{ font-size: 1rem; font-weight: 650; color: {p['ink']}; margin: 0; }}
.section-sub {{ font-size: 0.85rem; color: {p['ink_muted']}; margin: 0.15rem 0 0 0; }}

.kpi {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 10px; padding: 1rem 1.1rem;
       height: 128px; overflow: hidden; box-sizing: border-box; margin-bottom: 0.7rem; }}
.kpi-label {{ font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
             color: {p['ink_muted']}; }}
.kpi-value {{ font-size: 1.55rem; font-weight: 650; color: {p['ink']}; margin-top: 0.3rem; line-height: 1.2;
             font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 0.78rem; color: {p['ink_muted']}; margin-top: 0.35rem; line-height: 1.35; }}
.kpi-accent {{ border-top: 3px solid {p['accent']}; }}
.kpi-accent .kpi-value {{ color: {p['accent']}; }}
.kpi-success .kpi-value {{ color: {p['success']}; }}
.kpi-warn .kpi-value {{ color: {p['warn']}; }}
.kpi-danger .kpi-value {{ color: {p['danger']}; }}

.panel {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 10px; padding: 1rem 1.2rem; }}
.field-label {{ font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
               color: {p['ink_muted']}; margin-bottom: 0.2rem; }}
.field-value {{ font-size: 0.92rem; color: {p['ink']}; margin-bottom: 0.7rem; }}
.tag {{ display: inline-block; font-size: 0.8rem; font-weight: 600; padding: 0.1rem 0.6rem; border-radius: 6px; }}
.tag-ok {{ background: {p['success_soft']}; color: {p['success']}; }}
.tag-miss {{ background: {p['danger_soft']}; color: {p['danger']}; }}
.tag-label {{ background: {p['accent_soft']}; color: {p['accent']}; }}
.empty {{ background: {p['surface']}; border: 1px dashed {p['ink_faint']}; border-radius: 12px;
         padding: 2.2rem 2rem; text-align: left; margin: 1rem 0; }}
.empty-title {{ font-size: 1.15rem; font-weight: 650; margin: 0 0 0.4rem 0; }}
.empty-body {{ color: {p['ink_muted']}; margin: 0 0 0.9rem 0; }}
.empty .cmd {{ background: {p['canvas']}; border: 1px solid {p['line']}; border-radius: 8px; padding: 0.6rem 0.9rem;
              font-family: {MONO_STACK} !important; font-size: 0.82rem; margin: 0.4rem 0; white-space: pre-wrap;
              color: {p['ink']}; }}
.empty .cmd, .empty .cmd * {{ font-family: {MONO_STACK} !important; }}
.chiprows {{ display: flex; flex-direction: column; gap: 0.3rem; margin: 0.4rem 0 0.8rem 0; }}
.chiprow {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.3rem; background: {p['surface']};
           border: 1px solid {p['line']}; border-radius: 8px; padding: 0.35rem 0.6rem; }}
.chiprow .cid {{ font-family: {MONO_STACK} !important; font-size: 0.8rem; color: {p['ink']}; min-width: 4.5rem; }}
.achip {{ font-size: 0.72rem; padding: 0.08rem 0.45rem; border-radius: 999px; font-variant-numeric: tabular-nums; }}
.achip b {{ font-weight: 600; }}
.achip-ok {{ background: {p['success_soft']}; color: {p['success']}; }}
.achip-miss {{ background: {p['danger_soft']}; color: {p['danger']}; }}
.small-note {{ font-size: 0.78rem; color: {p['ink_faint']}; }}

button[kind="primary"] {{ background: {p['accent']}; border-color: {p['accent']}; border-radius: 8px; font-weight: 600; }}
button[kind="secondary"] {{ border-radius: 8px; border-color: {p['line']}; }}
[data-baseweb="tab-list"] {{ gap: 1.5rem; border-bottom: 1px solid {p['line']}; }}
[data-baseweb="tab"] {{ padding: 0.6rem 0.1rem; font-weight: 600; color: {p['ink_muted']}; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {p['accent']}; }}
[data-baseweb="tab-highlight"] {{ background-color: {p['accent']}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {p['line']}; border-radius: 10px; overflow: hidden;
                              background: {p['surface']}; }}
[data-testid="stAlert"] {{ border-radius: 10px; margin-top: 0.4rem; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 10px; }}
[data-testid="stExpander"] {{ border-radius: 10px; background: {p['surface']}; border-color: {p['line']}; }}
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {{ background: {p['surface']};
    border: 1px solid {p['line']}; border-radius: 10px; box-sizing: border-box; overflow: hidden; }}
[data-testid="stMetric"] {{ background: {p['surface']}; border: 1px solid {p['line']}; border-radius: 10px;
                           padding: 0.7rem 0.9rem; }}
"""


def style_tag():
    return f"<style>{css()}</style>"
