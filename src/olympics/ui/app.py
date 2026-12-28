"""Gradio Blocks application: 4 analytics tabs + AI Lab (4 models) + MLOps monitor."""
from __future__ import annotations

import os
import tempfile

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from olympics.analytics import charts as C
from olympics.config import MEDAL_COLORS, WANDB_ENTITY, WANDB_PROJECT, wandb_mode
from olympics.data.geo import flag_emoji
from olympics.monitoring.logger import InferenceMonitor
from olympics.services import Services

S: Services | None = None


def svc() -> Services:
    global S
    if S is None:
        S = Services()
    return S


# ============================================================================ helpers
def _filters(countries, sports, medals, genders):
    return C.Filters(countries or [], sports or [], medals or [], genders or [])


def wandb_url():
    return f"https://wandb.ai/{WANDB_ENTITY}/{WANDB_PROJECT}" if WANDB_ENTITY else "https://wandb.ai/home"


def gauge(p: float, title="P(medal)") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44, "color": "#f5cb46"}},
        title={"text": title, "font": {"size": 15, "color": "#cbd5e1"}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#64748b"}, "bar": {"color": "#d4af37", "thickness": 0.28},
               "bgcolor": "rgba(15, 23, 42, 0.7)", "bordercolor": "rgba(212, 175, 55, 0.25)",
               "steps": [{"range": [0, 18], "color": "rgba(148, 163, 184, 0.14)"},
                         {"range": [18, 50], "color": "rgba(56, 189, 248, 0.22)"},
                         {"range": [50, 100], "color": "rgba(212, 175, 55, 0.28)"}],
               "threshold": {"line": {"color": "#fb7185", "width": 3}, "thickness": 0.8, "value": 18.1}}))
    return C.style(fig, 300, legend=False).update_layout(margin=dict(t=60, b=10, l=30, r=30))


def shap_chart(shap: list[dict], base: float) -> go.Figure:
    df = pd.DataFrame(shap).iloc[::-1]
    colors = np.where(df.shap > 0, "#38bdf8", "#fb7185")
    fig = go.Figure(go.Bar(x=df.shap, y=df.feature, orientation="h", marker_color=colors,
                           hovertemplate="%{y}<br>contribution %{x:+.3f} log-odds<extra></extra>"))
    fig.add_vline(x=0, line_color="#64748b")
    fig.update_layout(title="Why? – top SHAP contributions (blue raises, coral lowers the odds)")
    return C.style(fig, 380, legend=False)


def base_chart(base: dict, p: float) -> go.Figure:
    names = list(base) + ["PodiumNet (stacked)"]
    vals = list(base.values()) + [p]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", text=[f"{v:.0%}" for v in vals], textposition="outside",
                           marker_color=["#38bdf8"] * len(base) + ["#d4af37"],
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(title="Ensemble members", xaxis=dict(range=[0, max(vals) * 1.3 + 0.02], tickformat=".0%"))
    return C.style(fig, 260, legend=False)


def verdict_html(out: dict, discipline: str) -> str:
    p, base = out["p_medal"], out["discipline_base_rate"]
    lift = p / base if base else np.nan
    conf = out["agreement"]
    level = "ok" if conf > 0.75 else "warn" if conf > 0.5 else "bad"
    ups = [s["feature"] for s in out["shap"] if s["shap"] > 0][:3]
    downs = [s["feature"] for s in out["shap"] if s["shap"] < 0][:2]
    tier = ("a <b>strong podium contender</b>" if p > 0.5 else "a <b>realistic medal hope</b>" if p > 0.3
            else "an <b>outside chance</b>" if p > 0.12 else "a <b>long shot</b>")
    return (f'<div class="verdict">This profile is {tier}: <b>{p:.0%}</b> calibrated probability of winning at least one '
            f'medal, <b>{lift:.1f}×</b> the {discipline} base rate ({base:.0%}).<br>'
            f'<span class="pill {level}">model agreement {conf:.0%}</span>'
            f'<span class="pill ok">latency {out["latency_ms"]:.0f} ms</span><br>'
            f'Pushing it up: {", ".join(ups) or "—"}. Holding it back: {", ".join(downs) or "—"}.</div>')


# ============================================================================ callbacks: analytics
def update_overview(countries, sports, medals, genders):
    w = svc().w
    d = C.apply_filters(w, _filters(countries, sports, medals, genders))
    table = C.standings(d["medals"]).head(50)
    table.insert(0, "Rank", range(1, len(table) + 1))
    table["country"] = table.country_code.map(flag_emoji) + " " + table.country
    return (C.kpi_html(C.kpis(w, d)), C.medal_donut(d["medals"]), C.top_standings(d["medals"]),
            C.medal_timeline(d["medals"]), table.drop(columns="country_code"))


def update_race(countries, sports, medals, genders):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    fig, day_str, n_days = C.race_frame(d["medals"], 0)
    return fig, gr.update(maximum=max(n_days - 1, 0), value=0, label=f"Day ({day_str})"), False, gr.Timer(active=False)


def render_race_day(day_idx, countries, sports, medals, genders):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    fig, day_str, _ = C.race_frame(d["medals"], int(day_idx or 0))
    return fig, gr.update(label=f"Day ({day_str})")


def toggle_race(playing):
    nxt = not bool(playing)
    return nxt, gr.Timer(active=nxt), ("⏸ Pause" if nxt else "▶ Play")


def step_race(day_idx, countries, sports, medals, genders):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    days = sorted(d["medals"].medal_date.dt.date.unique()) if not d["medals"].empty else []
    if not days:
        return C.empty(), 0, False, gr.Timer(active=False), "▶ Play"
    nxt = int(day_idx or 0) + 1
    if nxt >= len(days):
        fig, day_str, _ = C.race_frame(d["medals"], len(days) - 1)
        return fig, gr.update(value=len(days) - 1, label=f"Day ({day_str})"), False, gr.Timer(active=False), "▶ Play"
    fig, day_str, _ = C.race_frame(d["medals"], nxt)
    return fig, gr.update(value=nxt, label=f"Day ({day_str})"), True, gr.Timer(active=True), "⏸ Pause"


def restart_race(countries, sports, medals, genders):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    fig, day_str, n_days = C.race_frame(d["medals"], 0)
    return fig, gr.update(maximum=max(n_days - 1, 0), value=0, label=f"Day ({day_str})"), True, gr.Timer(active=True), "⏸ Pause"


def update_geo(countries, sports, medals, genders, metric, kind):
    w = svc().w
    d = C.apply_filters(w, _filters(countries, sports, medals, genders))
    return (C.choropleth(w, d["medals"], metric), C.hierarchy(d["medals"], kind), C.continent_compare(d["medals"]),
            C.country_compare(d["medals"], countries or []))


def update_athletes(countries, sports, medals, genders, by):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    a = d["athletes"]
    return C.age_violin(a, by), C.gender_split(a), C.height_box(a)


def athlete_choices(countries, sports, medals, genders):
    d = C.apply_filters(svc().w, _filters(countries, sports, medals, genders))
    a = d["athletes"].sort_values(["n_medals", "name"], ascending=[False, True])
    return gr.update(choices=(a.name + " · " + a.country_code).tolist()[:3000])


def show_profile(choice):
    if not choice or " · " not in choice:
        return "<div class='verdict'>Pick an athlete to see their profile card.</div>"
    s = svc()
    name, code = choice.rsplit(" · ", 1)
    a = s.w.athletes
    matches = a[(a.name == name) & (a.country_code == code)]
    if matches.empty:
        return "<div class='verdict'>No matching athlete found for the current selection.</div>"
    row = matches.iloc[0]
    sc = s.athlete_scores.set_index("code")["p_medal_oof"]
    return C.profile_card(row, float(sc.get(row.code, np.nan)))


def update_schedule(sports, day, medal_only, paris_only):
    w = svc().w
    s = w.schedules if not sports else w.schedules[w.schedules.discipline.isin(sports)]
    return C.gantt(s, day, medal_only), C.schedule_heatmap(s), C.venue_map(w, s, paris_only)


# ============================================================================ callbacks: AI
def run_medal(gender, age, height, height_unknown, discipline, country, n_events, team, coach, bio, bio_text, log=True):
    s = svc()
    code = country.split(" ")[-1].strip("()") if country else "FRA"
    out = s.predict_medal(gender, age, None if height_unknown else height, discipline, code, n_events, team, coach,
                          bio, bio_text, log=log)
    label = {"🥇 Medal": out["p_medal"], "No medal": 1 - out["p_medal"]}
    return (gauge(out["p_medal"]), label, verdict_html(out, discipline), shap_chart(out["shap"], out["shap_base_value"]),
            base_chart(out["base"], out["p_medal"]), out.get("request_id", ""), gr.update(visible=True))


def run_medal_silent(*args):
    return run_medal(*args, log=False)


def run_sensitivity(gender, age, height, height_unknown, discipline, country, n_events, team, coach, bio, bio_text, param):
    s = svc()
    code = country.split(" ")[-1].strip("()") if country else "FRA"
    base = dict(gender=gender, age=age, height=None if height_unknown else height, discipline=discipline,
                country_code=code, n_events=n_events, is_team_member=team, has_coach=coach,
                bio_completeness=bio, bio_text=bio_text)
    grids = {"age": np.arange(16, 46, 1), "height": np.arange(150, 216, 3), "n_events": np.arange(1, 7),
             "bio_completeness": np.linspace(0, 1, 11)}
    if param == "height" and height_unknown:
        base["height"] = 180
    df = s.sensitivity(base, param, list(grids[param]))
    fig = go.Figure(go.Scatter(x=df[param], y=df.p_medal, mode="lines+markers", line=dict(color="#257de0", width=2),
                               marker=dict(size=8, line=dict(color="white", width=1.5)),
                               hovertemplate=f"{param}=%{{x}}<br>P(medal)=%{{y:.1%}}<extra></extra>"))
    cur = base[param]
    if cur is not None:
        fig.add_vline(x=cur, line_dash="dot", line_color="#f47230", annotation_text="current")
    fig.update_layout(title=f"What-if: P(medal) as {param.replace('_', ' ')} varies (all else fixed)",
                      yaxis_tickformat=".1%")
    return C.style(fig, 340, legend=False)


def load_real_athlete(choice):
    if not choice:
        return [gr.update()] * 11
    name, code = choice.rsplit(" · ", 1)
    a = svc().w.athletes
    r = a[(a.name == name) & (a.country_code == code)].iloc[0]
    cname = f"{r.country} ({r.country_code})"
    text = " ".join(str(r[c]) for c in ("hobbies", "hero", "philosophy", "occupation") if isinstance(r[c], str))
    return (r.gender, float(r.age), float(r.height) if r.height == r.height else 180.0, r.height != r.height,
            r.discipline, cname, int(r.n_events), bool(r.is_team_member), isinstance(r.coach, str),
            float(round(r.bio_completeness, 2)), text[:600])


def send_feedback(rid, score):
    if rid:
        svc().monitor.feedback(rid, score)
        return gr.update(value="Thanks – feedback logged to W&B ✔︎")
    return gr.update(value="Run a prediction first")


def batch_predict(file):
    if file is None:
        return None, pd.DataFrame()
    df = pd.read_csv(file if isinstance(file, str) else file.name)
    out = svc().predict_medal_batch(df)
    path = os.path.join(tempfile.mkdtemp(), "podiumnet_predictions.csv")
    out.to_csv(path, index=False)
    return path, out.head(50)


def run_country(country, deleg_mult, coach_mult, log=True):
    s = svc()
    code = country.split(" ")[-1].strip("()")
    r = s.forecast_country(code, deleg_mult, coach_mult, log=log)
    fig = go.Figure()
    for i, t in enumerate(("Total", "Gold")):
        v = r[t]
        color = "#257de0" if t == "Total" else MEDAL_COLORS["Gold"]
        fig.add_bar(x=[t], y=[v["pred"]], name=f"{t} forecast", marker_color=color, width=0.45,
                    error_y=dict(type="data", symmetric=False, array=[v["hi90"] - v["pred"]],
                                 arrayminus=[v["pred"] - v["lo90"]], color="#444", thickness=1.5, width=10),
                    hovertemplate=f"{t}: %{{y:.1f}} (90% PI {v['lo90']:.1f}–{v['hi90']:.1f})<extra></extra>")
        fig.add_scatter(x=[t], y=[v["actual"]], mode="markers", name=f"{t} actual (Paris 2024)",
                        marker=dict(symbol="diamond", size=14, color="#f47230", line=dict(color="white", width=2)))
    fig.update_layout(title=f"MedalCast – {country} (bars = forecast, whiskers = 90% conformal interval)")
    md = (f"### {flag_emoji(code)} {country}\n"
          f"| | Forecast | 80% interval | 90% interval | Actual |\n|---|---|---|---|---|\n" +
          "\n".join(f"| **{t}** | {r[t]['pred']:.1f} | {r[t]['lo80']:.1f} – {r[t]['hi80']:.1f} | "
                    f"{r[t]['lo90']:.1f} – {r[t]['hi90']:.1f} | {r[t]['actual']} |" for t in ("Total", "Gold")) +
          f"\n\n*Scenario: delegation ×{deleg_mult:.2f}, coaches ×{coach_mult:.2f} · {r['latency_ms']:.0f} ms*")
    return C.style(fig, 380), md


def run_sport(height, age, gender, country, log=True):
    code = country.split(" ")[-1].strip("()") if country else None
    rec, twins = svc().match_sport(height, age, gender, code, log=log)
    fig = go.Figure(go.Bar(x=rec.probability, y=rec.discipline, orientation="h", marker_color="#00b894",
                           text=[f"{p:.0%} · {lift:.1f}× prior" for p, lift in zip(rec.probability, rec.lift_vs_prior)],
                           textposition="outside", hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(title="Best-matching disciplines for this body profile", yaxis=dict(autorange="reversed"),
                      xaxis=dict(tickformat=".0%", range=[0, rec.probability.max() * 1.45]))
    twins = twins.assign(gender=np.where(twins.is_female == 1, "F", "M")).drop(columns="is_female")
    return C.style(fig, 340, legend=False), twins


def archetype_fig():
    p = svc().archetypes.reset_index()
    fig = go.Figure()
    for i, (name, g) in enumerate(p.groupby("archetype")):
        fig.add_scatter(x=g.pc1, y=g.pc2, mode="markers+text", text=g.discipline, textposition="top center",
                        textfont=dict(size=10, color="#cbd5e1"), name=name,
                        marker=dict(size=np.sqrt(g.n_athletes) * 0.9 + 6, color=C.CATEGORICAL[i % 8],
                                    line=dict(color="#0f172a", width=1.8)),
                        hovertemplate="%{text}<br>" + name + "<extra></extra>")
    fig.update_layout(title="Discipline archetypes – K-Means (k=5) on 11 profile features, PCA projection",
                      xaxis_title="PC1", yaxis_title="PC2")
    tbl = p.groupby("archetype").agg(disciplines=("discipline", lambda x: ", ".join(sorted(x))),
                                     mean_age=("mean_age", "mean"), female_share=("female_share", "mean"),
                                     team_share=("team_share", "mean"), medal_hhi=("medal_hhi", "mean")).round(2)
    return C.style(fig, 600), tbl.reset_index()


# ============================================================================ callbacks: monitor
def monitor_view():
    h = InferenceMonitor.history()
    fb = InferenceMonitor.feedback_history()
    s = svc()
    if h.empty:
        empty = C.empty("No live predictions yet – use the AI Lab tabs")
        return "<div class='verdict'>No traffic yet.</div>", empty, empty, empty, pd.DataFrame()
    lat = h["latency_ms"]
    n_fb = len(fb)
    pos = (fb.score > 0).mean() if n_fb else float("nan")
    stats = {"Requests": len(h), "Sessions": h.session.nunique(), "p50 latency": f"{lat.median():.0f} ms",
             "p95 latency": f"{lat.quantile(.95):.0f} ms", "Feedback": n_fb,
             "👍 rate": f"{pos:.0%}" if n_fb else "–"}
    kp = C.kpi_html(stats)
    f1 = go.Figure()
    for ep, g in h.groupby("endpoint"):
        f1.add_scatter(x=g.ts, y=g.latency_ms, mode="markers", name=ep, marker=dict(size=8, line=dict(color="white", width=1)))
    f1.update_layout(title="Latency per request (ms)")
    med = h[h.endpoint == "medal"]
    ref = s.monitor.reference.get("p_medal")
    f2 = go.Figure()
    if ref:
        edges = np.array(ref["edges"])
        f2.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=ref["frac"], name="training (OOF)", marker_color="#38bdf8",
                   width=np.diff(edges) * 0.9)
    if not med.empty and ref:
        cnt, _ = np.histogram(np.clip(med["outputs.p_medal"], edges[0], edges[-1]), bins=edges)
        f2.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=cnt / max(cnt.sum(), 1), name="live", marker_color="#f5cb46",
                   width=np.diff(edges) * 0.45)
    f2.update_layout(title="Prediction distribution: live vs training", barmode="overlay", xaxis_tickformat=".0%")
    drift = s.monitor.drift_report()
    drows = [{"feature": k, "PSI": round(v, 3), "n": drift.get(f"{k}__n", 0),
              "status": "stable" if v < 0.1 else "moderate shift" if v < 0.25 else "major shift"}
             for k, v in drift.items() if "__n" not in k and v == v]
    dt = pd.DataFrame(drows)
    f3 = go.Figure()
    if not dt.empty:
        colors = dt.PSI.map(lambda v: "#34d399" if v < 0.1 else "#fbbf24" if v < 0.25 else "#fb7185")
        f3.add_bar(x=dt.feature, y=dt.PSI, marker_color=colors, text=dt.status, textposition="outside")
        f3.add_hline(y=0.1, line_dash="dot", line_color="#94a3b8")
        f3.add_hline(y=0.25, line_dash="dot", line_color="#fb7185")
    if dt.empty:
        f3.add_annotation(text=f"Drift needs ≥ 30 PodiumNet requests per feature (have {len(med)})", showarrow=False)
    f3.update_layout(title="Input/prediction drift – PSI vs training reference (0.1 / 0.25 thresholds)")
    recent = h.sort_values("ts", ascending=False).head(25).round(2)
    cols = [c for c in recent.columns if c.startswith(("inputs.", "outputs.")) or c in ("ts", "endpoint", "latency_ms")]
    return kp, C.style(f1, 320), C.style(f2, 320), C.style(f3, 320, legend=False), recent[cols]


# ============================================================================ layout
HERO = """<div id="hero">
<div class="hero-top"><span class="badge">✦ Paris 2024 · Official Analytics &amp; AI</span><span class="rings">🔵⚫🔴🟡🟢</span></div>
<h1>Olympic Intelligence Platform</h1>
<p>Interactive Paris 2024 analytics · 4 ML models (PodiumNet stacked ensemble, MedalCast conformal forecaster,
SportMatch recommender, Discipline Archetypes) · live MLOps monitoring with Weights &amp; Biases.</p>
</div>"""


def build() -> gr.Blocks:
    s = svc()
    w = s.w
    countries = sorted(w.athletes.country_code.unique())
    country_names = w.athletes.drop_duplicates("country_code").set_index("country_code").country
    country_labels = [f"{country_names[c]} ({c})" for c in countries]
    sports = sorted(w.athletes.discipline.unique())
    days = sorted(w.schedules.day.dt.strftime("%Y-%m-%d").unique())
    model_sports = sorted(s.fs.discipline.index)
    ath_sorted = w.athletes.sort_values(["n_medals", "name"], ascending=[False, True])
    initial_athletes = (ath_sorted.name + " · " + ath_sorted.country_code).tolist()[:3000]

    with gr.Blocks(title="Paris 2024 · Olympic Intelligence") as demo:
        gr.HTML(HERO)
        with gr.Group(elem_classes="filters"):
            with gr.Row():
                f_country = gr.Dropdown(countries, multiselect=True, label="🌍 Countries (NOC)", scale=3,
                                        info="empty = all")
                f_sport = gr.Dropdown(sports, multiselect=True, label="🏅 Sports / disciplines", scale=3, info="empty = all")
                f_medal = gr.CheckboxGroup(C.MEDALS, value=C.MEDALS, label="Medal type", scale=2)
                f_gender = gr.CheckboxGroup(["Female", "Male"], value=[], label="Gender", scale=1)
                f_reset = gr.Button("↺ Reset", scale=0, min_width=90)
        filters = [f_country, f_sport, f_medal, f_gender]

        with gr.Tabs():
            # ---------------------------------------------------------------- Tab 1
            with gr.Tab("📊 Overview"):
                kpi = gr.HTML()
                with gr.Row():
                    donut = gr.Plot(show_label=False, scale=1)
                    top10 = gr.Plot(show_label=False, scale=2)
                timeline = gr.Plot(show_label=False)
                with gr.Accordion("🏁 Animated medal race", open=False):
                    with gr.Row():
                        race_play = gr.Button("▶ Play", variant="primary", scale=0, min_width=110)
                        race_restart = gr.Button("↺ Restart", scale=0, min_width=110)
                        race_btn = gr.Button("Build for current filters", scale=0, min_width=180)
                        race_day = gr.Slider(0, 15, value=0, step=1, label="Day", scale=3)
                    race_playing = gr.State(False)
                    race_timer = gr.Timer(0.7, active=False)
                    race = gr.Plot(show_label=False)
                with gr.Accordion("📋 Full medal table", open=False):
                    table = gr.Dataframe(interactive=False, wrap=True)
            # ---------------------------------------------------------------- Tab 2
            with gr.Tab("🌍 Global & Continental") as tab_geo:
                with gr.Row():
                    metric = gr.Radio(["Total", "Gold", "Silver", "Bronze", "medals_per_100_athletes"], value="Total",
                                      label="Map metric")
                    kind = gr.Radio(["sunburst", "treemap"], value="sunburst", label="Hierarchy view")
                choro = gr.Plot(show_label=False)
                hier = gr.Plot(show_label=False)
                with gr.Row():
                    cont = gr.Plot(show_label=False)
                    comp = gr.Plot(show_label=False)
                gr.Plot(C.efficiency_scatter(w), show_label=False)
            # ---------------------------------------------------------------- Tab 3
            with gr.Tab("🏃 Athletes") as tab_ath:
                with gr.Row():
                    with gr.Column(scale=2):
                        ath = gr.Dropdown(choices=initial_athletes,
                                          label="🔎 Search an athlete (filtered by the global bar)",
                                          filterable=True, allow_custom_value=True,
                                          value="MARCHAND Leon · FRA")
                        card = gr.HTML()
                    with gr.Column(scale=3):
                        gr.Markdown("#### 🧠 Semantic bio search\nFree-text search over 11k athlete biographies "
                                    "(hobbies, heroes, philosophies...), TF-IDF bigram retrieval.")
                        q = gr.Textbox(value="hero Usain Bolt", placeholder="e.g. 'plays guitar', 'medical student'",
                                       label="Query (press Enter)")
                        qres = gr.Dataframe(interactive=False, wrap=True)
                by = gr.Radio(["discipline", "continent"], value="discipline", label="Age distribution grouped by")
                violin = gr.Plot(show_label=False)
                with gr.Row():
                    gsplit = gr.Plot(show_label=False)
                    hbox = gr.Plot(show_label=False)
            # ---------------------------------------------------------------- Tab 4
            with gr.Tab("📅 Competition Arena") as tab_arena:
                with gr.Row():
                    day = gr.Dropdown(days, value="2024-08-03", label="Day")
                    medal_only = gr.Checkbox(False, label="Medal sessions only")
                    paris_only = gr.Checkbox(True, label="Zoom on Paris (untick = all of France + Tahiti)")
                gantt_p = gr.Plot(show_label=False)
                vmap = gr.Plot(show_label=False)
                heat = gr.Plot(show_label=False)
            # ---------------------------------------------------------------- Tab 5 AI
            with gr.Tab("🤖 AI Lab") as tab_ai:
                with gr.Tabs():
                    with gr.Tab("🥇 PodiumNet – medal predictor") as tab_m1:
                        gr.Markdown("Stacked ensemble (tuned LightGBM · XGBoost · LogReg → logistic meta-learner on "
                                    "out-of-fold logits) trained on **pre-Games information only**. "
                                    "Load a real athlete or craft your own.")
                        with gr.Row():
                            with gr.Column(scale=2):
                                real = gr.Dropdown((w.athletes.name + " · " + w.athletes.country_code).tolist()[:12000],
                                                   label="⚡ Prefill from a real athlete", filterable=True, value=None)
                                with gr.Row():
                                    m_gender = gr.Radio(["Female", "Male"], value="Female", label="Gender")
                                    m_country = gr.Dropdown(country_labels, value="France (FRA)", label="Country")
                                m_disc = gr.Dropdown(model_sports, value="Swimming", label="Discipline")
                                with gr.Row():
                                    m_age = gr.Slider(14, 60, 24, step=0.5, label="Age")
                                    m_height = gr.Slider(140, 220, 178, step=1, label="Height (cm)")
                                m_hunk = gr.Checkbox(False, label="Height not reported")
                                with gr.Row():
                                    m_nev = gr.Slider(1, 8, 1, step=1, label="Events entered")
                                    m_bio = gr.Slider(0, 1, 0.45, step=0.05, label="Profile completeness")
                                with gr.Row():
                                    m_team = gr.Checkbox(False, label="Team-event athlete")
                                    m_coach = gr.Checkbox(True, label="Has a named coach")
                                m_text = gr.Textbox(lines=2, label="📝 Bio (optional – feeds the NLP features)",
                                                    placeholder="hobbies, hero, philosophy ...")
                                m_go = gr.Button("Predict", variant="primary")
                            with gr.Column(scale=3):
                                with gr.Row():
                                    g_plot = gr.Plot(show_label=False, scale=1)
                                    g_label = gr.Label(num_top_classes=2, label="Confidence", scale=1)
                                verdict = gr.HTML()
                                with gr.Row(visible=False) as fb_row:
                                    up = gr.Button("👍 Plausible", size="sm")
                                    down = gr.Button("👎 Implausible", size="sm")
                                    fb_msg = gr.Markdown()
                                rid = gr.State("")
                                shap_p = gr.Plot(show_label=False)
                                base_p = gr.Plot(show_label=False)
                        with gr.Row():
                            sens_param = gr.Radio(["age", "height", "n_events", "bio_completeness"], value="age",
                                                  label="What-if sensitivity on")
                            sens_go = gr.Button("Run what-if curve")
                        sens = gr.Plot(show_label=False)
                        with gr.Accordion("📦 Batch scoring (CSV upload)", open=False):
                            gr.Markdown("Columns: `gender, age, height, discipline, country_code` "
                                        "(+ optional `n_events, is_team_member, bio_completeness`).")
                            with gr.Row():
                                up_csv = gr.File(file_types=[".csv"], label="Upload CSV")
                                down_csv = gr.File(label="Predictions")
                            batch_tbl = gr.Dataframe(interactive=False)
                            gr.Examples([["examples/batch_example.csv"]], inputs=[up_csv])
                    with gr.Tab("🌐 MedalCast – country forecaster") as tab_m2:
                        gr.Markdown("Exposure-offset Poisson GBMs (delegation size + bottom-up athlete probabilities) "
                                    "with **split-conformal prediction intervals**. Move the sliders for a what-if scenario.")
                        with gr.Row():
                            c_country = gr.Dropdown(country_labels, value="France (FRA)", label="Country", scale=2)
                            c_del = gr.Slider(0.25, 3, 1, step=0.05, label="Delegation size ×", scale=2)
                            c_coach = gr.Slider(0.25, 3, 1, step=0.05, label="Coaches ×", scale=2)
                            c_go = gr.Button("Forecast", variant="primary", scale=1)
                        with gr.Row():
                            c_plot = gr.Plot(show_label=False, scale=3)
                            with gr.Column(scale=2):
                                c_md = gr.Markdown()
                        gr.Plot(C.country_over_under(s.country_scores), show_label=False)
                    with gr.Tab("🧬 SportMatch – which sport fits you?") as tab_m3:
                        gr.Markdown("Class-balanced multinomial model on 5k athletes with known height (14 disciplines) "
                                    "+ nearest-neighbour **athlete twins**.")
                        with gr.Row():
                            s_h = gr.Slider(140, 220, 185, step=1, label="Height (cm)")
                            s_a = gr.Slider(14, 50, 24, step=1, label="Age")
                            s_g = gr.Radio(["Female", "Male"], value="Male", label="Gender")
                            s_c = gr.Dropdown(country_labels, value="France (FRA)", label="Country")
                            s_go = gr.Button("Match me", variant="primary")
                        s_plot = gr.Plot(show_label=False)
                        s_twins = gr.Dataframe(label="Your athlete twins", interactive=False)
                    with gr.Tab("🗺️ Discipline archetypes") as tab_m4:
                        a_btn = gr.Button("Show clustering")
                        a_plot = gr.Plot(show_label=False)
                        a_tbl = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Tab("😲 Upsets & insights"):
                        gr.Plot(C.surprise_chart(s.athlete_scores), show_label=False)
                        sc = s.athlete_scores
                        miss = sc[sc.is_medallist == 0].nlargest(15, "p_medal_oof")[
                            ["name", "country", "discipline", "p_medal_oof"]].round(3)
                        gr.Markdown("#### Favourites that left without a medal (highest pre-Games P(medal))")
                        gr.Dataframe(miss, interactive=False)
            # ---------------------------------------------------------------- Tab 6 MLOps
            with gr.Tab("📡 MLOps Monitor") as tab_mon:
                mode = wandb_mode()
                gr.Markdown(f"**W&B mode:** `{mode}` · project **{WANDB_PROJECT}** → [{wandb_url()}]({wandb_url()})  \n"
                            "Every prediction is logged (inputs, outputs, latency) to `logs/inference.jsonl` and to a "
                            "W&B `inference` run; drift is the Population Stability Index against the training reference.")
                mon_kpi = gr.HTML()
                with gr.Row():
                    mon_lat = gr.Plot(show_label=False)
                    mon_dist = gr.Plot(show_label=False)
                mon_psi = gr.Plot(show_label=False)
                mon_tbl = gr.Dataframe(label="Most recent requests", interactive=False)
                with gr.Row():
                    mon_btn = gr.Button("⟳ Refresh now")
                    auto = gr.Checkbox(False, label="Auto-refresh every 10 s")
                timer = gr.Timer(10, active=False)
                with gr.Accordion("📇 Model card", open=False):
                    gr.JSON(s.model_card)
            with gr.Tab("ℹ️ About"):
                gr.Markdown(open(os.path.join(os.path.dirname(__file__), "about.md"), encoding="utf-8").read())

        # ------------------------------------------------------------------ wiring
        ov_out = [kpi, donut, top10, timeline, table]
        geo_out = [choro, hier, cont, comp]
        ath_out = [violin, gsplit, hbox]
        for f in filters:
            f.change(update_overview, filters, ov_out, api_visibility="private")
            f.change(update_geo, filters + [metric, kind], geo_out, api_visibility="private")
            f.change(update_athletes, filters + [by], ath_out, api_visibility="private")
            f.change(athlete_choices, filters, ath, api_visibility="private")
        f_sport.change(update_schedule, [f_sport, day, medal_only, paris_only], [gantt_p, heat, vmap], api_visibility="private")
        f_reset.click(lambda: ([], [], C.MEDALS, []), None, filters, api_visibility="private")
        race_btn.click(update_race, filters, [race, race_day, race_playing, race_timer], api_visibility="private")
        race_day.change(render_race_day, [race_day] + filters, [race, race_day], api_visibility="private")
        race_play.click(toggle_race, race_playing, [race_playing, race_timer, race_play], api_visibility="private")
        race_restart.click(restart_race, filters, [race, race_day, race_playing, race_timer, race_play], api_visibility="private")
        race_timer.tick(step_race, [race_day] + filters, [race, race_day, race_playing, race_timer, race_play], api_visibility="private")
        metric.change(update_geo, filters + [metric, kind], geo_out, api_visibility="private")
        kind.change(update_geo, filters + [metric, kind], geo_out, api_visibility="private")
        by.change(update_athletes, filters + [by], ath_out, api_visibility="private")
        ath.change(show_profile, ath, card, api_visibility="private")
        q.submit(lambda x: svc().search_bios(x), q, qres, api_visibility="private")
        for c in (day, medal_only, paris_only):
            c.change(update_schedule, [f_sport, day, medal_only, paris_only], [gantt_p, heat, vmap], api_visibility="private")

        m_inputs = [m_gender, m_age, m_height, m_hunk, m_disc, m_country, m_nev, m_team, m_coach, m_bio, m_text]
        m_go.click(run_medal, m_inputs, [g_plot, g_label, verdict, shap_p, base_p, rid, fb_row], api_visibility="private")
        real.change(load_real_athlete, real, m_inputs, api_visibility="private").then(
            run_medal, m_inputs, [g_plot, g_label, verdict, shap_p, base_p, rid, fb_row], api_visibility="private")
        sens_go.click(run_sensitivity, m_inputs + [sens_param], sens, api_visibility="private")
        up.click(lambda r: send_feedback(r, 1), rid, fb_msg, api_visibility="private")
        down.click(lambda r: send_feedback(r, -1), rid, fb_msg, api_visibility="private")
        up_csv.change(batch_predict, up_csv, [down_csv, batch_tbl], api_visibility="private")
        c_go.click(run_country, [c_country, c_del, c_coach], [c_plot, c_md], api_visibility="private")
        s_go.click(run_sport, [s_h, s_a, s_g, s_c], [s_plot, s_twins], api_visibility="private")
        a_btn.click(archetype_fig, None, [a_plot, a_tbl], api_visibility="private")
        mon_out = [mon_kpi, mon_lat, mon_dist, mon_psi, mon_tbl]
        mon_btn.click(monitor_view, None, mon_out, api_visibility="private")
        timer.tick(monitor_view, None, mon_out, api_visibility="private")
        auto.change(lambda on: gr.Timer(active=on), auto, timer, api_visibility="private")

        # initial render: only load the visible Overview tab so Render Free (512 MB RAM) never spikes/disconnects
        demo.load(update_overview, filters, ov_out, api_visibility="private")

        # lazy-load each tab on select so charts render reliably inside visible containers without startup bursts
        tab_geo.select(update_geo, filters + [metric, kind], geo_out, api_visibility="private")
        tab_ath.select(update_athletes, filters + [by], ath_out, api_visibility="private").then(
            show_profile, ath, card, api_visibility="private"
        ).then(lambda x: svc().search_bios(x), q, qres, api_visibility="private")
        tab_arena.select(update_schedule, [f_sport, day, medal_only, paris_only], [gantt_p, heat, vmap], api_visibility="private")
        tab_ai.select(run_medal_silent, m_inputs, [g_plot, g_label, verdict, shap_p, base_p, rid, fb_row], api_visibility="private")
        tab_m1.select(run_medal_silent, m_inputs, [g_plot, g_label, verdict, shap_p, base_p, rid, fb_row], api_visibility="private")
        tab_m2.select(lambda *x: run_country(*x, log=False), [c_country, c_del, c_coach], [c_plot, c_md], api_visibility="private")
        tab_m3.select(lambda *x: run_sport(*x, log=False), [s_h, s_a, s_g, s_c], [s_plot, s_twins], api_visibility="private")
        tab_m4.select(archetype_fig, None, [a_plot, a_tbl], api_visibility="private")
        tab_mon.select(monitor_view, None, mon_out, api_visibility="private")

        # programmatic API / MCP tools (plain-typed, documented functions)
        gr.api(api_medal_probability, api_name="medal_probability")
        gr.api(api_country_forecast, api_name="country_forecast")
        gr.api(api_sport_match, api_name="sport_match")
    return demo


# ============================================================================ API / MCP tools
def api_medal_probability(gender: str, age: float, discipline: str, country_code: str, height: float = 0.0,
                          n_events: int = 1, is_team_member: bool = False, bio_completeness: float = 0.43) -> dict:
    """Calibrated probability that an athlete wins at least one medal at Paris 2024 (PodiumNet).

    Args:
        gender: "Female" or "Male".
        age: age in years at the opening ceremony.
        discipline: Olympic discipline, e.g. "Swimming", "Athletics".
        country_code: 3-letter IOC code, e.g. "USA", "FRA".
        height: height in cm (0 = unknown).
        n_events: number of events entered.
        is_team_member: whether the athlete competes in a team event.
        bio_completeness: share (0-1) of the 14 biography fields filled in (training median 0.43).
    """
    out = svc().predict_medal(gender, age, height or None, discipline, country_code, n_events, is_team_member,
                              bio_completeness=bio_completeness)
    return {k: out[k] for k in ("p_medal", "agreement", "base", "shap", "request_id")}


def api_country_forecast(country_code: str, delegation_multiplier: float = 1.0) -> dict:
    """Forecast total and gold medals for a country with 80/90% conformal prediction intervals (MedalCast).

    Args:
        country_code: 3-letter IOC code.
        delegation_multiplier: scale the delegation size for a what-if scenario.
    """
    return svc().forecast_country(country_code, delegation_multiplier)


def api_sport_match(height: float, age: float, gender: str, country_code: str = "FRA") -> list:
    """Recommend the 5 Olympic disciplines that best fit a body profile (SportMatch).

    Args:
        height: height in cm.
        age: age in years.
        gender: "Female" or "Male".
        country_code: 3-letter IOC code (used for the continent prior).
    """
    rec, _ = svc().match_sport(height, age, gender, country_code)
    return rec.round(4).to_dict("records")


def launch():
    from olympics.ui.style import CSS, THEME
    port = int(os.getenv("PORT", 7860))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"[startup] Building Gradio UI for {host}:{port} ...", flush=True)
    demo = build()
    print(f"[startup] UI built, launching server on {host}:{port} ...", flush=True)
    demo.queue(default_concurrency_limit=2).launch(
        theme=THEME, css=CSS, server_name=host, server_port=port,
        share=os.getenv("GRADIO_SHARE") == "1", mcp_server=os.getenv("GRADIO_MCP", "1") == "1",
        footer_links=["api", "settings"], allowed_paths=["examples"])
