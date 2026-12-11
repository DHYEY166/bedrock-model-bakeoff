"""Small HTML pieces and number formats for the app. Every text value is escaped."""
from html import escape


def fmt_pct(v, digits=1):
    return "n/a" if v is None else f"{float(v) * 100:.{digits}f}%"


def fmt_ms(v):
    if v is None:
        return "n/a"
    v = float(v)
    return f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.2f} s"


def fmt_usd(v):
    if v is None:
        return "n/a"
    v = float(v)
    return f"${v:,.2f}" if abs(v) >= 1 else f"${v:.4f}"


def fmt_delta(v):
    return "n/a" if v is None else f"{float(v) * 100:+.1f} pts"


def kpi_card(label, value, sub="", tone="neutral"):
    cls = "kpi" + ("" if tone == "neutral" else f" kpi-{tone}")
    sub_html = f'<div class="kpi-sub">{escape(str(sub))}</div>' if sub else ""
    return (f'<div class="{cls}"><div class="kpi-label">{escape(str(label))}</div>'
            f'<div class="kpi-value">{escape(str(value))}</div>{sub_html}</div>')


def chips(items):
    """Small pills. Each item is a text or a (text, tone) pair with tone accent or warn."""
    out = []
    for c in items:
        text, tone = c if isinstance(c, tuple) else (c, "")
        out.append(f'<span class="chip{" chip-" + tone if tone else ""}">{escape(str(text))}</span>')
    return f'<div class="chips">{"".join(out)}</div>' if out else ""


def page_header(title, subtitle="", chips_=()):
    sub = f'<p class="page-sub">{escape(subtitle)}</p>' if subtitle else ""
    return f'<div class="page-head"><div class="page-title">{escape(title)}</div>{sub}{chips(chips_)}</div>'


def section(title, sub=""):
    sub_html = f'<p class="section-sub">{escape(sub)}</p>' if sub else ""
    return f'<div class="section"><p class="section-title">{escape(title)}</p>{sub_html}</div>'


def empty_state(title, body, commands=()):
    cmds = "".join(f'<div class="cmd">{escape(c)}</div>' for c in commands)
    return (f'<div class="empty"><p class="empty-title">{escape(title)}</p>'
            f'<p class="empty-body">{escape(body)}</p>{cmds}</div>')


def field(label, value):
    return (f'<div class="field-label">{escape(str(label))}</div>'
            f'<div class="field-value">{escape(str(value))}</div>')


def tag(text, kind="label"):
    return f'<span class="tag tag-{kind}">{escape(str(text))}</span>'
