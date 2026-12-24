"""Custom CSS + theme for the Gradio app."""
import gradio as gr

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue, secondary_hue=gr.themes.colors.orange, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)

CSS = """
.gradio-container {max-width: 1500px !important; margin: auto;}
#hero {background: linear-gradient(120deg,#0e3d7e 0%,#257de0 55%,#f47230 100%); color:#fff; border-radius:18px;
       padding:22px 28px; margin-bottom:10px;}
#hero h1 {margin:0; font-size:30px; color:#fff;} #hero p {margin:4px 0 0; opacity:.92; color:#fff;}
#hero .rings {font-size:28px; letter-spacing:2px;}
.filters {border:1px solid #e5e7eb; border-radius:14px; padding:8px 12px; background:#fafbff;}
.kpi-row {display:grid; grid-template-columns:repeat(6,minmax(120px,1fr)); gap:12px; margin:6px 0 4px;}
.kpi {background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:14px 16px; box-shadow:0 1px 2px rgba(0,0,0,.04);}
.kpi-icon {font-size:20px;} .kpi-value {font-size:28px; font-weight:700; color:#191919; line-height:1.15;}
.kpi-label {font-size:13px; color:#666; text-transform:uppercase; letter-spacing:.04em;}
.card {border:1px solid #e5e7eb; border-radius:18px; padding:18px; background:#fff; display:grid;
       grid-template-columns:96px 1fr; gap:6px 18px; align-items:center; color:#191919;}
.card .avatar {width:96px; height:96px; border-radius:50%; color:#fff; display:flex; align-items:center;
       justify-content:center; font-size:34px; font-weight:700;}
.card h2 {margin:0; font-size:24px; color:#191919;} .card .sub {color:#666; display:flex; gap:8px; align-items:center;}
.card .flag {height:18px; border-radius:3px; box-shadow:0 0 0 1px #ddd;} .card .medals {font-size:24px;}
.card table {grid-column:1 / span 2; width:100%; border-collapse:collapse; margin-top:8px; font-size:14px;}
.card th {text-align:left; color:#666; font-weight:500; width:140px; padding:5px 6px; border-bottom:1px solid #f0f0f0;}
.card td {padding:5px 6px; border-bottom:1px solid #f0f0f0;}
.card .pm {grid-column:1 / span 2; display:flex; gap:10px; align-items:center; font-size:14px; color:#444;}
.card .pm .bar {flex:1; height:10px; background:#eef2f7; border-radius:6px; overflow:hidden;}
.card .pm .bar div {height:100%; background:#257de0; border-radius:6px;}
.verdict {border-radius:14px; padding:14px 18px; font-size:15px; line-height:1.55; border:1px solid #e5e7eb; background:#fff; color:#191919;}
.verdict b {color:#0e3d7e;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; margin-right:6px;}
.pill.ok {background:#e6f6ec; color:#0a6b1d;} .pill.warn {background:#fff4dc; color:#8a5a00;} .pill.bad {background:#fde8e8; color:#a11d1e;}
footer {display:none !important;}
"""
