import re
from pathlib import Path

import pytest

pytest.importorskip("altair")
from bakeoff import results as R  # noqa: E402
from bakeoff.ui import charts, components, theme  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_palette_is_in_the_streamlit_config_and_the_design_doc():
    cfg = (ROOT / ".streamlit" / "config.toml").read_text()
    doc = (ROOT / "docs" / "design.md").read_text()
    assert f'primaryColor = "{theme.PALETTE["accent"]}"' in cfg
    assert f'textColor = "{theme.PALETTE["ink"]}"' in cfg
    assert f'backgroundColor = "{theme.PALETTE["surface"]}"' in cfg
    assert f'secondaryBackgroundColor = "{theme.PALETTE["canvas"]}"' in cfg
    for name, value in theme.PALETTE.items():
        assert value.lower() in doc.lower(), name
    assert theme.FONT_STACK.split(",")[0].strip("'\" ") in doc
    assert "gatherUsageStats = false" in cfg


def test_palette_is_valid_and_has_the_roles_the_sister_app_needs():
    for key in ("ink", "ink_muted", "line", "canvas", "surface", "accent", "accent_soft",
                "success", "success_soft", "warn", "warn_soft", "danger", "danger_soft"):
        assert re.fullmatch(r"#[0-9A-Fa-f]{6}", theme.PALETTE[key]), key


def test_css_uses_the_palette_and_no_external_fonts():
    css = theme.css()
    assert theme.PALETTE["accent"] in css and theme.PALETTE["ink"] in css
    assert "http" not in css and "@import" not in css


def test_kpi_card_escapes_text_and_sets_tone():
    html = components.kpi_card("Winner <b>", "<script>alert(1)</script>", "sub & more", tone="success")
    assert "<script>" not in html and "&lt;script&gt;" in html and "&amp;" in html
    assert "kpi-success" in html and "Winner &lt;b&gt;" in html


def test_formatters():
    assert components.fmt_pct(0.9729) == "97.3%" and components.fmt_pct(None) == "n/a"
    assert components.fmt_ms(850) == "850 ms" and components.fmt_ms(1234) == "1.23 s"
    assert components.fmt_usd(0.0123) == "$0.0123" and components.fmt_usd(2.5) == "$2.50"
    assert components.fmt_usd(None) == "n/a"
    assert components.fmt_delta(0.05) == "+5.0 pts" and components.fmt_delta(-0.1) == "-10.0 pts"


def test_header_and_empty_state_html():
    h = components.page_header("Model bake-off", "Card disputes", ["us-east-1", "7 models"])
    assert "Model bake-off" in h and "us-east-1" in h and "chip" in h
    e = components.empty_state("No results yet", "Run one.", ["bakeoff --estimate"])
    assert "No results yet" in e and "bakeoff --estimate" in e


def test_charts_build_from_a_leaderboard(mock_results_dir):
    r = R.load_results(mock_results_dir)
    board = R.leaderboard(r)
    for chart in (charts.tradeoff_chart(board), charts.latency_chart(board), charts.split_chart(R.per_split(r))):
        spec = chart.to_dict()
        assert spec["$schema"].startswith("https://vega.github.io/schema/vega-lite")
    assert charts.tradeoff_chart([]) is None and charts.split_chart([]) is None
    assert "cost_per_1k" in str(charts.tradeoff_chart(board).to_dict())


def test_chart_colors_come_from_the_palette(mock_results_dir):
    r = R.load_results(mock_results_dir)
    text = str(charts.tradeoff_chart(R.leaderboard(r)).to_dict()) + str(charts.split_chart(R.per_split(r)).to_dict())
    assert theme.PALETTE["accent"] in text
