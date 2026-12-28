"""Plotly figure builders + global filter logic for the analytics tabs.

Colour roles (see features.md · "Visual design system"):
  * medal identity  -> fixed semantic gold / silver / bronze (always labelled)
  * categorical     -> fixed-order validated palette, colour follows the entity
  * magnitude       -> single-hue blue ramp (choropleth, heatmaps)
  * polarity        -> diverging blue <-> grey <-> red (surprise index)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from olympics.config import MEDAL_COLORS
from olympics.data.geo import flag_emoji
from olympics.data.loader import Warehouse

CATEGORICAL = ["#38bdf8", "#f5cb46", "#34d399", "#fb7185", "#a78bfa", "#fb923c", "#2dd4bf", "#f472b6"]
SEQ_BLUE = ["#0c2340", "#113a66", "#185691", "#2274bd", "#3898e0", "#65bef5", "#a8dcff"]
DIVERGING = [[0, "#38bdf8"], [0.5, "#1e293b"], [1, "#fb7185"]]
MEDALS = ["Gold", "Silver", "Bronze"]
GENDER_COLORS = {"Male": CATEGORICAL[0], "Female": CATEGORICAL[1], "M": CATEGORICAL[0], "W": CATEGORICAL[1],
                 "X": CATEGORICAL[2], "O": CATEGORICAL[3]}
CONTINENT_COLORS = dict(zip(["Europe", "Asia", "North America", "Africa", "Oceania", "South America",
                             "Refugee Team", "Other"], CATEGORICAL))
TEXT = "#e5ecf6"
TEXT_2 = "#94a3b8"
GRID = "rgba(148, 163, 184, 0.14)"


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=90 if legend else 56, b=10),
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=TEXT),
        title_font=dict(family="Space Grotesk, Inter, sans-serif", size=16, color="#f8fafc"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title_y=0.98, title_yanchor="top",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None, font=dict(color=TEXT)),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="rgba(212,175,55,0.45)", font_size=13, font_color="#f8fafc"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_2)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=TEXT_2)
    return fig


def empty(msg: str = "No data for the current filters") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=15, color=TEXT_2))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 300, legend=False)


# ----------------------------------------------------------------------------- filters
@dataclass
class Filters:
    countries: list[str]
    sports: list[str]
    medals: list[str]
    genders: list[str]

    def is_empty(self):
        return not (self.countries or self.sports)


def apply_filters(w: Warehouse, f: Filters) -> dict[str, pd.DataFrame]:
    a, m, ml, s = w.athletes, w.medals, w.medallists, w.schedules
    if f.countries:
        a = a[a.country_code.isin(f.countries)]
        m = m[m.country_code.isin(f.countries)]
        ml = ml[ml.country_code.isin(f.countries)]
    if f.sports:
        a = a[a.disciplines_list.map(lambda d: bool(set(d) & set(f.sports)))]
        m = m[m.discipline.isin(f.sports)]
        ml = ml[ml.discipline.isin(f.sports)]
        s = s[s.discipline.isin(f.sports)]
    medals = f.medals or MEDALS
    m = m[m.medal.isin(medals)]
    ml = ml[ml.medal.isin(medals)]
    if f.genders:
        a = a[a.gender.isin(f.genders)]
        gmap = {"Male": ["M"], "Female": ["W"]}
        codes = sum((gmap.get(g, []) for g in f.genders), []) + ["X", "O"]
        m = m[m.gender.isin(codes)]
    return {"athletes": a, "medals": m, "medallists": ml, "schedules": s}


def standings(m: pd.DataFrame) -> pd.DataFrame:
    if m.empty:
        return pd.DataFrame(columns=["country_code", "country", "Gold", "Silver", "Bronze", "Total"])
    t = m.pivot_table(index=["country_code", "country"], columns="medal", values="event", aggfunc="count",
                      fill_value=0).reindex(columns=MEDALS, fill_value=0).reset_index()
    t["Total"] = t[MEDALS].sum(axis=1)
    return t.sort_values(["Gold", "Silver", "Bronze"], ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- Tab 1 overview
def kpis(w: Warehouse, d: dict) -> dict:
    a, m, s = d["athletes"], d["medals"], d["schedules"]
    return {
        "Athletes": len(a), "Countries": a.country_code.nunique(), "Sports": a.discipline.nunique(),
        "Medals": len(m), "Events": s.loc[s.event_medal == 1, ["discipline", "event"]].drop_duplicates().shape[0],
        "Female share": f"{(a.gender == 'Female').mean():.0%}" if len(a) else "–",
    }


def kpi_html(k: dict) -> str:
    icons = {"Athletes": "🏃", "Countries": "🌍", "Sports": "🏅", "Medals": "🥇", "Events": "📅", "Female share": "⚖️"}
    cards = "".join(
        f'<div class="kpi"><div class="kpi-icon">{icons.get(n, "")}</div>'
        f'<div class="kpi-value">{v:,}</div><div class="kpi-label">{n}</div></div>' if isinstance(v, (int, np.integer))
        else f'<div class="kpi"><div class="kpi-icon">{icons.get(n, "")}</div><div class="kpi-value">{v}</div>'
             f'<div class="kpi-label">{n}</div></div>'
        for n, v in k.items())
    return f'<div class="kpi-row">{cards}</div>'


def medal_donut(m: pd.DataFrame) -> go.Figure:
    if m.empty:
        return empty()
    c = m.medal.value_counts().reindex(MEDALS).dropna()
    fig = go.Figure(go.Pie(labels=c.index, values=c.values, hole=0.62, sort=False,
                           marker=dict(colors=[MEDAL_COLORS[x] for x in c.index], line=dict(color="white", width=2)),
                           textinfo="label+value", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(c.sum())}</b><br>medals", showarrow=False, font=dict(size=18))
    return style(fig.update_layout(title="Medal distribution"), 380, legend=False)


def top_standings(m: pd.DataFrame, n: int = 10) -> go.Figure:
    t = standings(m).head(n)
    if t.empty:
        return empty()
    t["label"] = t.country_code.map(flag_emoji) + " " + t.country
    fig = go.Figure()
    for med in MEDALS:
        fig.add_bar(y=t.label, x=t[med], name=med, orientation="h", marker_color=MEDAL_COLORS[med],
                    marker_line=dict(color="white", width=1),
                    hovertemplate=f"%{{y}}<br>{med}: %{{x}}<extra></extra>")
    fig.update_layout(barmode="stack", title=f"Top {len(t)} medal standings (ranked by gold)",
                      yaxis=dict(autorange="reversed"), legend_traceorder="normal")
    return style(fig, 420)


def medal_timeline(m: pd.DataFrame) -> go.Figure:
    if m.empty:
        return empty()
    t = m.groupby([m.medal_date.dt.date, "medal"]).size().unstack(fill_value=0).reindex(columns=MEDALS, fill_value=0)
    t = t.cumsum()
    fig = go.Figure()
    for med in MEDALS:
        fig.add_scatter(x=t.index, y=t[med], name=med, mode="lines",
                        line=dict(color=MEDAL_COLORS[med], width=2, dash={"Gold": "solid", "Silver": "dash", "Bronze": "dot"}[med]),
                        hovertemplate=f"%{{x}}<br>{med}s awarded so far: %{{y}}<extra></extra>")
    fig.update_layout(title="Cumulative medals awarded per day", hovermode="x unified")
    return style(fig, 360)


def race_frame(m: pd.DataFrame, day_idx: int = 0, n: int = 10) -> tuple[go.Figure, str, int]:
    """Single frame of the cumulative medal race (works 100% natively in Gradio gr.Plot)."""
    if m.empty:
        return empty(), "—", 0
    top = standings(m).head(n).country_code.tolist()
    sub = m[m.country_code.isin(top)]
    countries = sorted(sub.drop_duplicates("country").country.tolist())
    code_map = sub.drop_duplicates("country").set_index("country")["country_code"].to_dict()
    days = sorted(m.medal_date.dt.date.unique())
    idx = max(0, min(int(day_idx), len(days) - 1))
    d = days[idx]

    c_final = sub.groupby("country").size().reindex(countries, fill_value=0)
    max_val = int(c_final.max()) if len(c_final) else 1

    c = sub[sub.medal_date.dt.date <= d].groupby("country").size().reindex(countries, fill_value=0)
    fdf = pd.DataFrame({"country": c.index.tolist(), "medals": [int(v) for v in c.values]}).sort_values(
        "medals", ascending=True
    )
    labels = [f"{flag_emoji(code_map.get(cn, ''))} {cn}" for cn in fdf["country"].tolist()]
    colors = [CATEGORICAL[countries.index(cn) % len(CATEGORICAL)] for cn in fdf["country"].tolist()]
    xs = fdf["medals"].tolist()

    fig = go.Figure(go.Bar(
        x=xs, y=labels, orientation="h",
        text=[str(v) for v in xs], textposition="outside",
        textfont=dict(color="#f8fafc", size=12),
        marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=1)),
        hovertemplate="%{y}: %{x} medals<extra></extra>",
    ))
    fig.update_layout(
        title=f"🏁 Cumulative Medal Race — {d}  (Day {idx + 1} of {len(days)})",
        xaxis=dict(range=[0, int(max_val * 1.18) + 1], title="Cumulative medals"),
        yaxis=dict(categoryorder="array", categoryarray=labels, title=None),
    )
    return style(fig, 440, legend=False), str(d), len(days)


def race_standings(m: pd.DataFrame, n: int = 10) -> go.Figure:
    """Animated 'bar chart race' of cumulative total medals by day (pure Python lists for Gradio compatibility)."""
    if m.empty:
        return empty()
    top = standings(m).head(n).country_code.tolist()
    sub = m[m.country_code.isin(top)]
    countries = sub.drop_duplicates("country").country.tolist()
    days = sorted(m.medal_date.dt.date.unique())

    daily = []
    max_val = 1
    for d in days:
        c = sub[sub.medal_date.dt.date <= d].groupby("country").size().reindex(countries, fill_value=0)
        fdf = pd.DataFrame({"country": c.index.tolist(), "medals": [int(v) for v in c.values]}).sort_values(
            "medals", ascending=True
        )
        xs = [int(v) for v in fdf["medals"].tolist()]
        ys = [str(v) for v in fdf["country"].tolist()]
        max_val = max(max_val, max(xs, default=1))
        daily.append((str(d), xs, ys))

    init_day, init_x, init_y = daily[0]
    bar_colors = [CATEGORICAL[countries.index(c) % len(CATEGORICAL)] for c in init_y]
    fig = go.Figure(
        data=[go.Bar(
            x=init_x, y=init_y, orientation="h",
            text=[str(v) for v in init_x], textposition="outside",
            textfont=dict(color="#f8fafc", size=12),
            marker=dict(color=bar_colors),
            hovertemplate="%{y}: %{x} medals<extra></extra>",
        )],
        frames=[
            go.Frame(
                name=d,
                data=[go.Bar(
                    x=xs, y=ys, orientation="h",
                    text=[str(v) for v in xs], textposition="outside",
                    textfont=dict(color="#f8fafc", size=12),
                    marker=dict(color=[CATEGORICAL[countries.index(c) % len(CATEGORICAL)] for c in ys]),
                    hovertemplate="%{y}: %{x} medals<extra></extra>",
                )],
                layout=go.Layout(
                    title=dict(text=f"Medal race – {d}"),
                    yaxis=dict(categoryorder="array", categoryarray=ys),
                ),
            )
            for d, xs, ys in daily
        ],
    )
    fig.update_layout(
        title=f"Medal race – {init_day} (press ▶)",
        xaxis=dict(range=[0, int(max_val * 1.18) + 1], title="Cumulative medals"),
        yaxis=dict(categoryorder="array", categoryarray=init_y, title=None),
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.0, y=1.18, xanchor="left", yanchor="top",
            bgcolor="#111a2e", bordercolor="rgba(212,175,55,0.5)", font=dict(color="#f5cb46", size=13),
            direction="left", pad=dict(r=10, t=0),
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=550, redraw=True), fromcurrent=True,
                                      transition=dict(duration=350, easing="cubic-in-out"))]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                        transition=dict(duration=0))]),
            ],
        )],
        sliders=[dict(
            active=0, x=0.0, y=-0.08, len=1.0,
            currentvalue=dict(prefix="Date: ", font=dict(color="#f5cb46", size=13)),
            font=dict(color="#cbd5e1", size=11),
            activebgcolor="#d4af37", bgcolor="rgba(148,163,184,0.22)",
            bordercolor="rgba(212,175,55,0.25)",
            pad=dict(b=10, t=30),
            steps=[dict(label=d[5:], method="animate",
                        args=[[d], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                        transition=dict(duration=0))])
                   for d, _, _ in daily],
        )],
    )
    return style(fig, 520, legend=False).update_layout(margin=dict(l=10, r=20, t=88, b=80))


# ----------------------------------------------------------------------------- Tab 2 geo
def choropleth(w: Warehouse, m: pd.DataFrame, metric: str = "Total") -> go.Figure:
    t = standings(m)
    if t.empty:
        return empty()
    t["iso3"] = t.country_code.map(w.nocs.set_index("code")["iso3"])
    deleg = w.athletes.groupby("country_code").size()
    t["athletes"] = t.country_code.map(deleg)
    t["medals_per_100_athletes"] = (t["Total"] / t["athletes"] * 100).round(1)
    col = metric if metric in t else "Total"
    fig = px.choropleth(t, locations="iso3", color=col, hover_name="country",
                        hover_data={"iso3": False, "Gold": True, "Silver": True, "Bronze": True, "Total": True,
                                    "athletes": True, "medals_per_100_athletes": True},
                        color_continuous_scale=SEQ_BLUE, projection="natural earth")
    fig.update_geos(showcountries=True, countrycolor="rgba(148,163,184,0.28)", showcoastlines=False, showframe=False,
                    landcolor="#111a2e", bgcolor="rgba(0,0,0,0)")
    fig.update_layout(title=f"{col.replace('_', ' ').capitalize()} by country",
                      coloraxis_colorbar=dict(title=None, thickness=12))
    return style(fig, 480, legend=False)


def hierarchy(m: pd.DataFrame, kind: str = "sunburst") -> go.Figure:
    if m.empty:
        return empty()
    t = m.groupby(["continent", "country", "discipline", "medal"]).size().reset_index(name="medals")
    fn = px.sunburst if kind == "sunburst" else px.treemap
    fig = fn(t, path=["continent", "country", "discipline", "medal"], values="medals", color="continent",
             color_discrete_map=CONTINENT_COLORS)
    fig.update_traces(hovertemplate="%{label}<br>%{value} medals<extra></extra>", marker_line_color="white",
                      marker_line_width=1)
    fig.update_traces(maxdepth=3)
    fig.update_layout(title="Medal hierarchy: continent → country → sport → medal (click a slice to drill down)")
    return style(fig, 560, legend=False)


def continent_compare(m: pd.DataFrame) -> go.Figure:
    if m.empty:
        return empty()
    t = m.groupby(["continent", "medal"]).size().unstack(fill_value=0).reindex(columns=MEDALS, fill_value=0)
    t = t.loc[t.sum(1).sort_values(ascending=False).index]
    fig = go.Figure()
    for med in MEDALS:
        fig.add_bar(x=t.index, y=t[med], name=med, marker_color=MEDAL_COLORS[med],
                    hovertemplate=f"%{{x}}<br>{med}: %{{y}}<extra></extra>")
    fig.update_layout(barmode="group", title="Continents side by side", bargap=0.25, bargroupgap=0.08)
    return style(fig, 400)


def country_compare(m: pd.DataFrame, codes: list[str]) -> go.Figure:
    if m.empty or not codes:
        return empty("Pick 2+ countries in the global filter to compare them")
    t = standings(m[m.country_code.isin(codes)])
    fig = go.Figure()
    for med in MEDALS:
        fig.add_bar(x=t.country, y=t[med], name=med, marker_color=MEDAL_COLORS[med],
                    hovertemplate=f"%{{x}}<br>{med}: %{{y}}<extra></extra>")
    fig.update_layout(barmode="group", title="Selected countries – grouped medal comparison")
    return style(fig, 400)


def efficiency_scatter(w: Warehouse) -> go.Figure:
    t = standings(w.medals)
    deleg = w.athletes.groupby("country_code").size().rename("athletes")
    t = t.merge(deleg, left_on="country_code", right_index=True)
    t["continent"] = t.country_code.map(w.nocs.set_index("code")["continent"])
    fig = px.scatter(t, x="athletes", y="Total", color="continent", hover_name="country", log_x=True,
                     size="Gold", size_max=30, color_discrete_map=CONTINENT_COLORS)
    fig.update_traces(marker=dict(line=dict(color="white", width=1.5)))
    fig.update_layout(title="Delegation size vs medals (bubble = golds, log x)")
    return style(fig, 460)


# ----------------------------------------------------------------------------- Tab 3 athletes
def age_violin(a: pd.DataFrame, by: str = "discipline", top: int = 15) -> go.Figure:
    if a.empty:
        return empty()
    keep = a[by].value_counts().head(top).index
    sub = a[a[by].isin(keep)]
    order = sub.groupby(by)["age"].median().sort_values().index.tolist()
    fig = px.violin(sub, x=by, y="age", color="gender", box=True, points=False,
                    category_orders={by: order}, color_discrete_map=GENDER_COLORS)
    fig.update_layout(title=f"Age distribution by {by} (top {len(keep)} by size)", violinmode="group")
    fig.update_xaxes(tickangle=-35, title=None)
    return style(fig, 460)


def gender_split(a: pd.DataFrame) -> go.Figure:
    if a.empty:
        return empty()
    t = a.groupby(["discipline", "gender"]).size().unstack(fill_value=0)
    t = t.reindex(columns=["Female", "Male"], fill_value=0)
    t = t.div(t.sum(1), axis=0).sort_values("Female")
    fig = go.Figure()
    for g in ("Female", "Male"):
        if g in t:
            fig.add_bar(y=t.index, x=t[g], name=g, orientation="h", marker_color=GENDER_COLORS[g],
                        hovertemplate=f"%{{y}}<br>{g}: %{{x:.0%}}<extra></extra>")
    fig.add_vline(x=0.5, line_dash="dot", line_color=TEXT_2)
    fig.update_layout(barmode="stack", title="Gender balance per discipline", xaxis_tickformat=".0%",
                      yaxis=dict(dtick=1, tickfont_size=11), bargap=0.15)
    return style(fig, max(380, 22 * len(t) + 120))


def height_box(a: pd.DataFrame) -> go.Figure:
    sub = a.dropna(subset=["height"])
    if sub.empty:
        return empty("No height data for this selection")
    order = sub.groupby("discipline")["height"].median().sort_values().index.tolist()
    fig = px.box(sub, x="discipline", y="height", color="gender", category_orders={"discipline": order},
                 color_discrete_map=GENDER_COLORS, points=False)
    fig.update_layout(title="Height by discipline (cm) – only sports that report height")
    fig.update_xaxes(tickangle=-35, title=None)
    return style(fig, 440)


def profile_card(row: pd.Series, p_medal: float | None = None) -> str:
    from olympics.data.geo import flag_url
    name = row.get("name_tv") or row.get("name")
    initials = "".join(x[0] for x in str(name).split()[:2]).upper()
    flag = flag_url(row["country_code"], 80)
    hue = CATEGORICAL[hash(row["country_code"]) % len(CATEGORICAL)]
    avatar = (f'<div class="avatar" style="background:{hue}">{initials}</div>')
    medals = "".join(["🥇"] * int(row.get("n_gold", 0)) + ["🥈"] * int(row.get("n_silver", 0)) +
                     ["🥉"] * int(row.get("n_bronze", 0))) or "—"
    fmt = lambda v, u="": "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.0f}{u}"  # noqa: E731
    rows = [("Country", f"{row['country']} ({row['country_code']})"), ("Gender", row["gender"]),
            ("Age", fmt(row.get("age"), " y")), ("Height", fmt(row.get("height"), " cm")),
            ("Weight", fmt(row.get("weight"), " kg")),
            ("Disciplines", ", ".join(row.get("disciplines_list") or [])),
            ("Events", ", ".join(row.get("events_list") or [])), ("Coach", row.get("coach") or "—"),
            ("Birth place", ", ".join(str(x) for x in (row.get("birth_place"), row.get("birth_country")) if isinstance(x, str)) or "—"),
            ("Languages", row.get("lang") or "—"), ("Occupation", row.get("occupation") or "—"),
            ("Hobbies", row.get("hobbies") or "—"), ("Hero", row.get("hero") or "—"),
            ("Philosophy", row.get("philosophy") or "—")]
    table = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows if v and v != "—" or k in ("Country", "Age"))
    pm = ""
    if p_medal is not None:
        pm = (f'<div class="pm"><span>PodiumNet pre-Games medal probability</span>'
              f'<div class="bar"><div style="width:{p_medal*100:.0f}%"></div></div><b>{p_medal:.0%}</b></div>')
    flag_img = f'<img class="flag" src="{flag}" alt="{row["country_code"]} flag">' if flag else ""
    return (f'<div class="card">{avatar}<div class="card-head"><h2>{name}</h2>'
            f'<div class="sub">{flag_img}{row["country"]} · {row["discipline"]}</div>'
            f'<div class="medals">{medals}</div></div>{pm}<table>{table}</table></div>')


# ----------------------------------------------------------------------------- Tab 4 schedule
def gantt(s: pd.DataFrame, day=None, medal_only: bool = False) -> go.Figure:
    sub = s.dropna(subset=["start", "end"])
    if day:
        sub = sub[sub.day.dt.strftime("%Y-%m-%d") == str(day)]
    if medal_only:
        sub = sub[sub.event_medal == 1]
    if sub.empty:
        return empty("No sessions for this selection")
    if len(sub) > 400:
        sub = sub.sort_values("start").head(400)
    sub = sub.assign(kind=np.where(sub.event_medal == 1, "Medal session", "Other session"))
    fig = px.timeline(sub, x_start="start", x_end="end", y="discipline", color="kind",
                      hover_data={"event": True, "phase": True, "venue": True, "kind": False},
                      color_discrete_map={"Medal session": "#D4AF37", "Other session": CATEGORICAL[0]})
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(title=f"Competition schedule{' – ' + str(day) if day else ''} (Paris time)")
    return style(fig, max(420, 22 * sub.discipline.nunique()))


def schedule_heatmap(s: pd.DataFrame) -> go.Figure:
    if s.empty:
        return empty()
    t = s.groupby([s.day.dt.strftime("%b %d"), "discipline"]).size().unstack(fill_value=0).T
    t = t[sorted(t.columns, key=lambda d: pd.to_datetime(d + " 2024"))]
    fig = go.Figure(go.Heatmap(z=t.values, x=t.columns, y=t.index, colorscale=SEQ_BLUE, xgap=2, ygap=2,
                               hovertemplate="%{y}<br>%{x}: %{z} sessions<extra></extra>",
                               colorbar=dict(thickness=10)))
    fig.update_layout(title="Sessions per discipline per day")
    return style(fig, max(420, 15 * len(t)), legend=False)


def venue_map(w: Warehouse, s: pd.DataFrame, paris_only: bool = True) -> go.Figure:
    v = w.venues.dropna(subset=["lat"]).copy()
    counts = s["venue_canonical"].value_counts() if "venue_canonical" in s else pd.Series(dtype=int)
    v["sessions"] = v.venue.map(counts).fillna(0).astype(int)
    v = v[v.sessions > 0] if len(s) < len(w.schedules) else v
    if paris_only:
        v = v[(v.lat.between(48.6, 49.1)) & (v.lon.between(1.8, 2.8))]
    if v.empty:
        return empty("No venues for this selection")
    v["sports_txt"] = v.sports_list.map(lambda x: ", ".join(x))
    fig = px.scatter_map(v, lat="lat", lon="lon", size=np.sqrt(v.sessions + 1), hover_name="venue",
                         hover_data={"sports_txt": True, "sessions": True, "city": True, "lat": False, "lon": False},
                         color_discrete_sequence=[CATEGORICAL[1]], zoom=10.3 if paris_only else 4.6,
                         center={"lat": 48.86, "lon": 2.33} if paris_only else {"lat": 46.6, "lon": 2.5},
                         map_style="carto-positron", size_max=28)
    fig.update_layout(title="Venues (bubble ∝ √sessions)")
    return style(fig, 560, legend=False)


# ----------------------------------------------------------------------------- AI insights
def surprise_chart(scores: pd.DataFrame, n: int = 12) -> go.Figure:
    up = scores[scores.is_medallist == 1].nsmallest(n, "p_medal_oof").assign(kind="Upset medallists")
    fig = go.Figure(go.Bar(
        y=up.name + " (" + up.country_code + ", " + up.discipline + ")", x=up.p_medal_oof, orientation="h",
        marker_color=CATEGORICAL[1], hovertemplate="%{y}<br>pre-Games P(medal) = %{x:.1%}<extra></extra>"))
    fig.update_layout(title="Biggest upsets – medallists the model gave the lowest chance",
                      xaxis_tickformat=".1%", yaxis=dict(autorange="reversed"))
    return style(fig, 440, legend=False)


def country_over_under(cs: pd.DataFrame, n: int = 12) -> go.Figure:
    t = cs.assign(delta=cs["Total"] - cs["Total_oof"])
    t = pd.concat([t.nlargest(n, "delta"), t.nsmallest(n, "delta")]).sort_values("delta")
    lim = float(t.delta.abs().max())
    fig = go.Figure(go.Bar(y=t.country, x=t.delta, orientation="h",
                           marker=dict(color=t.delta, colorscale=DIVERGING, cmin=-lim, cmax=lim),
                           customdata=np.stack([t["Total"], t["Total_oof"]], axis=1),
                           hovertemplate="%{y}<br>actual %{customdata[0]:.0f} vs expected %{customdata[1]:.1f}"
                                         "<br>Δ %{x:+.1f}<extra></extra>"))
    fig.add_vline(x=0, line_color=TEXT_2)
    fig.update_layout(title="Over- & under-performers vs MedalCast expectation (actual − expected)")
    return style(fig, 600, legend=False)
