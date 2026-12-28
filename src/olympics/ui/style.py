"""Dark Paris 2024 Luxury theme & custom CSS for the Gradio app."""
import gradio as gr

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#fef9e7", c100="#fdf0c0", c200="#f9e083", c300="#f5cb46",
        c400="#eab829", c500="#d4af37", c600="#b38d22", c700="#8c6b17",
        c800="#664d10", c900="#43320a", c950="#261c05",
    ),
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#070b14",
    body_background_fill_dark="#070b14",
    body_text_color="#e5ecf6",
    body_text_color_dark="#e5ecf6",
    body_text_color_subdued="#94a3b8",
    body_text_color_subdued_dark="#94a3b8",
    background_fill_primary="#0d1424",
    background_fill_primary_dark="#0d1424",
    background_fill_secondary="#111a2e",
    background_fill_secondary_dark="#111a2e",
    block_background_fill="rgba(13, 20, 36, 0.78)",
    block_background_fill_dark="rgba(13, 20, 36, 0.78)",
    block_border_color="rgba(212, 175, 55, 0.16)",
    block_border_color_dark="rgba(212, 175, 55, 0.16)",
    block_label_text_color="#cbd5e1",
    block_label_text_color_dark="#cbd5e1",
    block_title_text_color="#f8fafc",
    block_title_text_color_dark="#f8fafc",
    border_color_primary="rgba(148, 163, 184, 0.18)",
    border_color_primary_dark="rgba(148, 163, 184, 0.18)",
    input_background_fill="rgba(15, 23, 42, 0.9)",
    input_background_fill_dark="rgba(15, 23, 42, 0.9)",
    input_border_color="rgba(148, 163, 184, 0.25)",
    input_border_color_dark="rgba(148, 163, 184, 0.25)",
    button_primary_background_fill="linear-gradient(135deg, #d4af37 0%, #f5cb46 50%, #c99722 100%)",
    button_primary_background_fill_dark="linear-gradient(135deg, #d4af37 0%, #f5cb46 50%, #c99722 100%)",
    button_primary_text_color="#070b14",
    button_primary_text_color_dark="#070b14",
    button_secondary_background_fill="rgba(30, 41, 59, 0.85)",
    button_secondary_background_fill_dark="rgba(30, 41, 59, 0.85)",
    button_secondary_text_color="#e2e8f0",
    button_secondary_text_color_dark="#e2e8f0",
    button_secondary_border_color="rgba(212, 175, 55, 0.25)",
    button_secondary_border_color_dark="rgba(212, 175, 55, 0.25)",
    table_even_background_fill="rgba(15, 23, 42, 0.65)",
    table_even_background_fill_dark="rgba(15, 23, 42, 0.65)",
    table_odd_background_fill="rgba(10, 16, 30, 0.85)",
    table_odd_background_fill_dark="rgba(10, 16, 30, 0.85)",
    table_text_color="#e2e8f0",
    table_text_color_dark="#e2e8f0",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');

body, .gradio-container {
    background:
        radial-gradient(ellipse 80% 50% at 15% 0%, rgba(212, 175, 55, 0.10), transparent 55%),
        radial-gradient(ellipse 70% 45% at 88% 8%, rgba(56, 189, 248, 0.11), transparent 55%),
        #070b14 !important;
    color: #e5ecf6 !important;
}
.gradio-container {max-width: 1540px !important; margin: auto; padding: 14px 18px 28px !important;}

/* Hero Banner */
#hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, rgba(13, 21, 38, 0.96) 0%, rgba(19, 32, 60, 0.94) 52%, rgba(28, 24, 16, 0.95) 100%);
    border: 1px solid rgba(212, 175, 55, 0.35);
    border-radius: 22px;
    padding: 26px 32px;
    margin-bottom: 14px;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
#hero::after {
    content: "";
    position: absolute;
    top: -60px; right: -40px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(212, 175, 55, 0.22) 0%, transparent 70%);
    pointer-events: none;
}
#hero .hero-top {display: flex; align-items: center; gap: 12px; margin-bottom: 8px;}
#hero .badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 999px;
    background: rgba(212, 175, 55, 0.14);
    border: 1px solid rgba(212, 175, 55, 0.45);
    color: #f5cb46; font-size: 11px; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase;
}
#hero .rings {font-size: 18px; letter-spacing: 3px; opacity: 0.95;}
#hero h1 {
    margin: 0;
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 32px; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(95deg, #ffffff 0%, #f5cb46 58%, #38bdf8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
#hero p {margin: 6px 0 0; color: #b6c4d8; font-size: 14.5px; max-width: 920px; line-height: 1.5;}

/* Global Filter Bar */
.filters {
    position: relative;
    z-index: 50;
    overflow: visible !important;
    background: rgba(15, 23, 42, 0.92) !important;
    border: 1px solid rgba(212, 175, 55, 0.24) !important;
    border-radius: 16px !important;
    padding: 10px 14px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
}
.filters .gr-box, .filters .form, .filters .wrap, .filters .row, .filters > div {
    overflow: visible !important;
}

/* Fix Gradio 6 Dropdown / Multiselect containers & scrollable option lists */
.wrap, .wrap-inner, .secondary-wrap {
    overflow: visible !important;
}
.wrap-inner {
    background: rgba(15, 23, 42, 0.96) !important;
    border-color: rgba(148, 163, 184, 0.28) !important;
    color: #f1f5f9 !important;
    min-height: 42px;
}
.wrap-inner input {
    background: transparent !important;
    color: #f8fafc !important;
}
ul.options {
    z-index: 9999 !important;
    background: #0d1424 !important;
    border: 1px solid rgba(212, 175, 55, 0.38) !important;
    border-radius: 12px !important;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.65) !important;
    color: #e2e8f0 !important;
    max-height: 260px !important;
    overflow-y: auto !important;
}
ul.options li.item {
    background: transparent !important;
    color: #e2e8f0 !important;
    padding: 8px 12px !important;
}
ul.options li.item:hover,
ul.options li.item.active,
ul.options li.item[aria-selected="true"] {
    background: rgba(212, 175, 55, 0.18) !important;
    color: #f5cb46 !important;
}
.token {
    background: rgba(212, 175, 55, 0.16) !important;
    border: 1px solid rgba(212, 175, 55, 0.42) !important;
    color: #f5cb46 !important;
    border-radius: 8px !important;
}
.token span, .token-remove {
    color: #f5cb46 !important;
}

/* Tabs */
.tabs {position: relative; z-index: 1;}
.tab-nav {
    border-bottom: 1px solid rgba(148, 163, 184, 0.18) !important;
    gap: 6px; padding-bottom: 6px;
}
.tab-nav button {
    border-radius: 10px !important;
    color: #94a3b8 !important;
    font-weight: 600 !important;
    padding: 8px 14px !important;
    transition: all 0.18s ease;
    border: 1px solid transparent !important;
}
.tab-nav button:hover {
    color: #f8fafc !important;
    background: rgba(255, 255, 255, 0.05) !important;
}
.tab-nav button.selected {
    color: #f5cb46 !important;
    background: rgba(212, 175, 55, 0.12) !important;
    border: 1px solid rgba(212, 175, 55, 0.42) !important;
    box-shadow: 0 0 18px rgba(212, 175, 55, 0.12);
}

/* KPI Cards */
.kpi-row {display: grid; grid-template-columns: repeat(6, minmax(120px, 1fr)); gap: 12px; margin: 8px 0 10px;}
.kpi {
    position: relative; overflow: hidden;
    background: linear-gradient(160deg, rgba(17, 26, 46, 0.90) 0%, rgba(11, 17, 32, 0.92) 100%);
    border: 1px solid rgba(212, 175, 55, 0.20);
    border-radius: 16px;
    padding: 16px 18px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28);
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.kpi:hover {transform: translateY(-2px); border-color: rgba(245, 203, 70, 0.55);}
.kpi::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #d4af37, #38bdf8);
    opacity: 0.7;
}
.kpi-icon {font-size: 20px; margin-bottom: 4px;}
.kpi-value {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 29px; font-weight: 700; color: #f8fafc; line-height: 1.15;
}
.kpi-label {font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px;}

/* Athlete Profile Card */
.card {
    background: linear-gradient(155deg, rgba(17, 26, 46, 0.94) 0%, rgba(10, 15, 28, 0.96) 100%);
    border: 1px solid rgba(212, 175, 55, 0.28);
    border-radius: 20px;
    padding: 20px;
    display: grid; grid-template-columns: 92px 1fr; gap: 8px 18px; align-items: center;
    color: #e5ecf6;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
}
.card .avatar {
    width: 92px; height: 92px; border-radius: 50%; color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 32px; font-weight: 700;
    border: 2px solid rgba(212, 175, 55, 0.65);
    box-shadow: 0 0 22px rgba(212, 175, 55, 0.22);
}
.card h2 {margin: 0; font-family: 'Space Grotesk', 'Inter', sans-serif; font-size: 23px; color: #f8fafc;}
.card .sub {color: #94a3b8; display: flex; gap: 8px; align-items: center; font-size: 14px;}
.card .flag {height: 18px; border-radius: 3px; box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.2);}
.card .medals {font-size: 22px; margin-top: 2px;}
.card table {grid-column: 1 / span 2; width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px;}
.card th {text-align: left; color: #94a3b8; font-weight: 500; width: 140px; padding: 6px 8px; border-bottom: 1px solid rgba(148, 163, 184, 0.12);}
.card td {padding: 6px 8px; color: #e2e8f0; border-bottom: 1px solid rgba(148, 163, 184, 0.12);}
.card .pm {
    grid-column: 1 / span 2; display: flex; gap: 10px; align-items: center;
    font-size: 13.5px; color: #cbd5e1; margin-top: 6px;
    padding: 8px 12px; border-radius: 12px;
    background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.22);
}
.card .pm .bar {flex: 1; height: 9px; background: rgba(148, 163, 184, 0.18); border-radius: 6px; overflow: hidden;}
.card .pm .bar div {height: 100%; background: linear-gradient(90deg, #38bdf8, #d4af37); border-radius: 6px;}
.card .pm b {color: #f5cb46;}

/* AI Verdict Box & Status Pills */
.verdict {
    border-radius: 16px; padding: 16px 20px; font-size: 15px; line-height: 1.6;
    border: 1px solid rgba(212, 175, 55, 0.28);
    background: linear-gradient(155deg, rgba(17, 26, 46, 0.92) 0%, rgba(12, 18, 34, 0.94) 100%);
    color: #e2e8f0;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}
.verdict b {color: #f5cb46;}
.pill {
    display: inline-block; padding: 3px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600; margin: 6px 6px 4px 0;
}
.pill.ok {background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35);}
.pill.warn {background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35);}
.pill.bad {background: rgba(244, 63, 94, 0.16); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.35);}

/* Plotly containers & Markdown polish */
.plot-container, .styler {border-radius: 16px !important;}
a {color: #38bdf8 !important;}
a:hover {color: #f5cb46 !important;}
footer {display: none !important;}
"""
