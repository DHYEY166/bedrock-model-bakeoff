"""Altair charts in the app palette. Each function returns None when there is nothing to draw."""
import altair as alt

from bakeoff.ui.theme import FONT_STACK, PALETTE

P = PALETTE


def _style(chart, height):
    return (chart.properties(height=height, padding={"left": 6, "right": 14, "top": 8, "bottom": 4})
            .configure_view(strokeWidth=0, fill=P["surface"])
            .configure(background=P["surface"], font=FONT_STACK)
            .configure_axis(labelColor=P["ink_muted"], titleColor=P["ink_muted"], labelFontSize=11,
                            titleFontSize=11, titleFontWeight="normal", gridColor=P["line"],
                            domainColor=P["line"], tickColor=P["line"], labelLimit=240)
            .configure_legend(labelColor=P["ink_muted"], titleColor=P["ink_muted"], labelFontSize=11,
                              titleFontSize=11, orient="top", symbolType="square"))


def _log_ticks(lo, hi):
    """Round tick values (1, 2, 5 times a power of ten) that cover lo to hi."""
    ticks, k = [], -4
    while 10.0 ** k <= hi * 10:
        for m in (1, 2, 5):
            v = m * 10.0 ** k
            if lo / 1.6 <= v <= hi * 1.6:
                ticks.append(round(v, 6))
        k += 1
    return ticks or None


def tradeoff_chart(board):
    """Accuracy against cost per 1,000 cases. Bubble size is median latency. The winner is blue."""
    pts = [b for b in board if b.get("accuracy") is not None and b.get("cost_per_1k") is not None]
    if not pts:
        return None
    data = [{"name": b["name"], "accuracy": b["accuracy"], "cost_per_1k": b["cost_per_1k"],
             "p50": b["p50"] or 0, "group": "Recommended" if b.get("is_winner") else "Other models",
             "side": i % 2} for i, b in enumerate(pts)]
    costs = [d["cost_per_1k"] for d in data]
    use_log = min(costs) > 0 and max(costs) / min(costs) > 8
    lo = max(0.0, min(d["accuracy"] for d in data) - 0.08)
    ticks = _log_ticks(min(costs), max(costs)) if use_log else None
    x = alt.X("cost_per_1k:Q", title="Cost per 1,000 cases (USD, log scale)" if use_log else "Cost per 1,000 cases (USD)",
              scale=alt.Scale(type="log" if use_log else "linear", nice=True, zero=False),
              axis=alt.Axis(format="$,.2f", tickCount=5, **({"values": ticks} if ticks else {})))
    y = alt.Y("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[lo, 1.0]), axis=alt.Axis(format="%"))
    color = alt.Color("group:N", title=None, scale=alt.Scale(domain=["Recommended", "Other models"],
                                                              range=[P["accent"], P["ink_faint"]]))
    base = alt.Chart(alt.Data(values=data))
    points = base.mark_circle(opacity=0.9, stroke=P["surface"], strokeWidth=1.5).encode(
        x=x, y=y, color=color,
        size=alt.Size("p50:Q", title="Median latency (ms)", scale=alt.Scale(range=[90, 700]), legend=None),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%"),
                 alt.Tooltip("cost_per_1k:Q", title="Cost per 1k", format="$,.4f"),
                 alt.Tooltip("p50:Q", title="p50 ms", format=",.0f")])
    above = base.transform_filter("datum.side == 0").mark_text(align="left", dx=10, dy=-10, fontSize=11,
                                                              color=P["ink"]).encode(x=x, y=y, text="name:N")
    below = base.transform_filter("datum.side == 1").mark_text(align="left", dx=10, dy=12, fontSize=11,
                                                              color=P["ink"]).encode(x=x, y=y, text="name:N")
    return _style(points + above + below, 360)


def latency_chart(board):
    """Median and 95th percentile latency per model, fastest first."""
    pts = [b for b in board if b.get("p50") is not None]
    if not pts:
        return None
    pts = sorted(pts, key=lambda b: b["p50"])
    data = [{"name": b["name"], "p50": b["p50"], "p95": b["p95"] if b.get("p95") is not None else b["p50"]}
            for b in pts]
    order = [d["name"] for d in data]
    base = alt.Chart(alt.Data(values=data))
    y = alt.Y("name:N", sort=order, title=None)
    p95 = base.mark_bar(color=P["line_strong"], height=18).encode(
        y=y, x=alt.X("p95:Q", title="Latency (ms)", axis=alt.Axis(format=",.0f")),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("p95:Q", title="p95 ms", format=",.0f")])
    p50 = base.mark_bar(color=P["accent"], height=18).encode(
        y=y, x="p50:Q", tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("p50:Q", title="p50 ms", format=",.0f")])
    return _style(p95 + p50, 360)


def split_chart(rows):
    """Accuracy on each split for every model. The second split (holdout) is blue."""
    pts = [r for r in rows if r.get("accuracy") is not None]
    if not pts:
        return None
    names = []
    for r in pts:
        if r["split"] not in names:
            names.append(r["split"])
    palette = [P["ink_faint"], P["accent"]] + [P["ink_muted"]] * 4
    models = []
    for r in pts:
        if r["name"] not in models:
            models.append(r["name"])
    base = alt.Chart(alt.Data(values=[{"name": r["name"], "split": r["split"], "accuracy": r["accuracy"],
                                       "cases": r["cases"]} for r in pts]))
    enc_y = alt.Y("name:N", sort=models, title=None)
    bars = base.mark_bar(height=11).encode(
        y=enc_y, yOffset=alt.YOffset("split:N", sort=names),
        x=alt.X("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("split:N", title=None, sort=names,
                        scale=alt.Scale(domain=names, range=palette[: len(names)])),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("split:N", title="Split"),
                 alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%"), alt.Tooltip("cases:Q", title="Cases")])
    text = base.mark_text(align="left", dx=4, fontSize=10, color=P["ink_muted"]).encode(
        y=enc_y, yOffset=alt.YOffset("split:N", sort=names), x="accuracy:Q", text=alt.Text("accuracy:Q", format=".0%"))
    return _style(bars + text, max(260, 56 * len(models)))
