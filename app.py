"""India's Monsoon Rainfall Prediction - Streamlit website.

Pages: Overview, Database, Dataset Explorer, Algorithm, What-if Predictor, Model Comparison, Explain a Year.
Data: NOAA (ocean signals) + IMD (rainfall), 1951-2026. Built from build_data.py / build_results.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model as M

HERE = Path(__file__).parent
st.set_page_config(page_title="India's Monsoon Rainfall Prediction", page_icon="🌧️", layout="wide")

# ----------------------------------------------------------------------------- colours (validated)
WET, DRY, NEUTRAL = "#257de0", "#c93a3b", "#8c8c8c"
ORANGE, INK, INK2, GRID = "#f47230", "#191919", "#5b6470", "#e8edf3"
ENSO_COLORS = {"La Niña": WET, "Neutral": NEUTRAL, "El Niño": ORANGE}
LEVEL_COLORS = {"Low": "#0aac23", "Usual": NEUTRAL, "Elevated": "#d28e05", "High": "#dc3c3d"}
DIVERGING = [[0, DRY], [0.5, "#d4d4d4"], [1, "#1757ac"]]

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1250px;}
  h1 {letter-spacing: -0.01em;}
  .hero {background: linear-gradient(120deg, #0f2a4a 0%, #134a7c 55%, #1b64be 100%); color: #fff; border-radius: 16px;
         padding: 26px 30px; margin-bottom: 18px;}
  .hero h1 {color: #fff; margin: 0 0 6px; font-size: 2.1rem;}
  .hero p {color: #dbe8f7; margin: 0; font-size: 1.05rem;}
  .card {border: 1px solid #e3e8ef; border-radius: 12px; padding: 14px 16px; background: #fff; height: 100%;}
  .card h4 {margin: 0 0 4px; font-size: 1rem;}
  .card p {margin: 0; color: #5b6470; font-size: .93rem;}
  .stepnum {display: inline-block; width: 26px; height: 26px; border-radius: 50%; background: #257de0; color: #fff;
            text-align: center; line-height: 26px; font-weight: 700; margin-right: 8px; font-size: .9rem;}
  .sec {display:flex; align-items:center; gap:10px; margin: 26px 0 6px;}
  .sec .n {width: 30px; height: 30px; border-radius: 8px; background: #191919; color: #fff; display:flex; align-items:center;
           justify-content:center; font-weight: 700;}
  .sec h3 {margin: 0;}
  .pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .85rem; font-weight: 600; color: #fff;}
  .note {background: #f4f7fb; border-left: 4px solid #257de0; padding: 10px 14px; border-radius: 6px; font-size: .95rem;}
  .timeline {display:flex; gap:4px; margin: 6px 0 4px;}
  .timeline div {flex:1; text-align:center; padding: 8px 2px; border-radius: 6px; font-size: .85rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    df = pd.read_csv(HERE / "data" / "monsoon_dataset_1951_2026.csv")
    res = json.loads((HERE / "results" / "results.json").read_text())
    return df, res


DF, RES = load()
REGIONS = {"All-India": "india"} | ({"South Interior Karnataka": "sik"} if "sik" in RES else {})


def region_cfg(key):
    if key == "india":
        return dict(key="india", name="All-India", target="India_Rain_Pct", deficit="India_Deficient", line=90.0,
                    unit="% of long period average (LPA = 868.6 mm)")
    return dict(key="sik", name="South Interior Karnataka", target="SIK_Rain_Pct", deficit="SIK_Deficient", line=80.0,
                unit="% of normal")


def category(p, key):
    if key == "india":  # IMD all-India categories
        return "Deficient" if p < 90 else "Below normal" if p < 96 else "Normal" if p <= 104 else "Above normal" if p <= 110 else "Excess"
    d = p - 100  # IMD sub-division categories
    return "Large deficient" if d <= -60 else "Deficient" if d <= -20 else "Normal" if d < 20 else "Excess" if d < 60 else "Large excess"


@st.cache_resource
def main_model(key):
    c = region_cfg(key)
    hist = DF[(DF.Year <= 2025) & DF[c["target"]].notna()]
    return M.MainModel(hist, c["target"], c["line"])


def style(fig, h=380, legend=True):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=80 if legend else 45, b=10),
                      font=dict(family="Source Sans Pro, system-ui, sans-serif", size=13, color=INK),
                      hoverlabel=dict(bgcolor="#fff", font_size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0), title=dict(y=0.97, yanchor="top", x=0.01))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#c9d2de")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c9d2de")
    return fig


def kpi(col, label, value, delta=None, delta_color=None, help=None):
    """Metric card without up/down arrows (our notes are labels, not changes)."""
    try:
        col.metric(label, value, delta, delta_color="off", delta_arrow="off", help=help, border=True)
    except TypeError:  # older Streamlit
        col.metric(label, value, delta, delta_color="off", help=help)


SIK_WARNING = ("**South Interior Karnataka: the model has no proven skill here.** In leave-one-year-out testing, no model beats "
               "simply saying 'normal' for this region — end-of-May ocean signals do not reliably predict its June–September rain. "
               "Treat the Karnataka numbers as an experiment, not a forecast.")


def sik_warning(c):
    if c["key"] == "sik":
        st.warning(SIK_WARNING, icon="⚠️")


def section(n, title):
    st.markdown(f'<div class="sec"><div class="n">{n}</div><h3>{title}</h3></div>', unsafe_allow_html=True)


def pill(text, color):
    return f'<span class="pill" style="background:{color}">{text}</span>'


def label(f):
    return M.FEATURE_INFO[f][0]


def rain_bars(d, c, pred=None, title=""):
    y = d[c["target"]]
    fig = go.Figure(go.Bar(
        x=d.Year, y=y - 100, base=100, marker=dict(color=(y - 100).clip(-30, 30), colorscale=DIVERGING, cmin=-30, cmax=30, line=dict(width=0)),
        customdata=np.stack([d.Year, y, [category(v, c["key"]) for v in y], d.ENSO_During_Monsoon, d.IOD_Phase_May], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>Rainfall: %{customdata[1]:.1f}%<br>%{customdata[2]}<br>"
                      "ENSO during monsoon: %{customdata[3]}<br>IOD in May: %{customdata[4]}<extra></extra>", name="Actual rainfall"))
    if pred is not None:
        fig.add_trace(go.Scatter(x=pred[0], y=pred[1], mode="lines+markers", line=dict(color=INK, width=2), marker=dict(size=5),
                                 name="Model forecast (year left out)", hovertemplate="%{x}: forecast %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=c["line"], line=dict(color=DRY, dash="dash", width=1.5),
                  annotation_text=f"Deficient below {c['line']:.0f}%", annotation_position="bottom left", annotation_font_color=DRY)
    fig.add_hline(y=100, line=dict(color=INK2, width=1))
    style(fig, 400).update_layout(title=title, yaxis_title=c["unit"], bargap=0.15, xaxis_range=[d.Year.min() - 0.7, d.Year.max() + 0.7])
    return fig


# ============================================================================= pages
def page_home():
    st.markdown('<div class="hero"><h1>🌧️ India\'s Monsoon Rainfall Prediction</h1>'
                '<p>Forecasting June–September monsoon rainfall from Pacific and Indian Ocean signals observed by the end of May, '
                'using 76 years of official NOAA and IMD data (1951–2026).</p></div>', unsafe_allow_html=True)
    R = RES["india"]
    f = R["forecast_2026"]
    st.subheader("The 2026 test: a real forecast for a year the model never saw")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Our 2026 forecast", f"{f['pred']}%", category(f["pred"], "india"), delta_color="off",
              help="Model trained only on 1951–2025, then given the end-of-May 2026 ocean readings.")
    kpi(c2, "Drought risk", f"{f['risk']:.0f}%", f"{f['level']} · a usual year is {R['base_rate']:.0f}%", delta_color="off",
              help="Chance that rainfall ends below 90% of normal (IMD's 'deficient' line).")
    kpi(c3, "Actual 2026 (IMD)", f"{f['actual']}%", category(f["actual"], "india"), delta_color="off")
    kpi(c4, "IMD forecast, 29 May", "90%", "±4% model error", delta_color="off")
    st.caption(f"Our forecast was {f['pred'] - f['actual']:+.1f} percentage points from the observed value and flagged a "
               f"{f['risk']:.0f}% drought risk — more than three times the usual {R['base_rate']:.0f}%.")

    d = DF[DF.Year <= 2026]
    pred_years = R["years"] + [2026]
    pred_vals = R["main_pred"] + [f["pred"]]
    st.plotly_chart(rain_bars(d, region_cfg("india"), (pred_years, pred_vals),
                              "All-India June–September rainfall, 1951–2026: actual vs the model's forecast"), width="stretch")
    st.caption("Bars: IMD observed rainfall (red = drier than normal, blue = wetter). Line: the model's forecast for each year, "
               "made with that year left out of training, so every point is a fair test.")

    st.subheader("How it works")
    cols = st.columns(4)
    steps = [("Read the oceans", "Ten NOAA readings of the Pacific (El Niño), the Indian Ocean (IOD) and air pressure (SOI), February to May."),
             ("Standardise", "Each reading becomes a z-score: how unusual it is compared with 1951–2025."),
             ("Weigh and add", "A Ridge regression learned from 75 monsoons how much each signal pushes rainfall up or down."),
             ("Forecast + risk", "Out comes the expected rainfall (% of normal) and the chance of a drought (below 90%).")]
    for col, (i, (t, p)) in zip(cols, enumerate(steps, 1)):
        col.markdown(f'<div class="card"><h4><span class="stepnum">{i}</span>{t}</h4><p>{p}</p></div>', unsafe_allow_html=True)

    if "sik" in RES:
        st.caption("Use the **Region** switch in the sidebar to repeat every test for South Interior Karnataka — a much harder region to forecast.")
    st.subheader("Explore the project")
    links = [(page_database, "Every data source, with links and downloads"),
             (page_explorer, "Filter and chart all 76 monsoons"),
             (page_algorithm, "Model, flowchart, pseudocode, run it live"),
             (page_whatif, "Move the ocean sliders, see the forecast"),
             (page_compare, "Six models tested year by year"),
             (page_explain, "SHAP: why the model said what it said")]
    cols = st.columns(3)
    for i, (pg, desc) in enumerate(links):
        with cols[i % 3].container(border=True):
            st.page_link(PAGES[pg])
            st.caption(desc)


def page_database():
    st.title("🗄️ Database")
    st.markdown('<div class="note"><b>What database did we use?</b> Five official, public datasets — four from the US National Oceanic '
                'and Atmospheric Administration (<b>NOAA</b>) for the ocean signals, and the India Meteorological Department '
                '(<b>IMD</b>) for rainfall. 76 monsoon seasons, 1951–2026. Every number in the model comes from a downloaded '
                'source file: nothing was typed in by hand, estimated or filled in.</div>', unsafe_allow_html=True)

    section(1, "Data sources")
    src = pd.DataFrame([
        ["All-India monsoon rainfall, June–September (% departure from LPA)", "IMD", "1951–2025", "What we predict (target)",
         "https://mausam.imd.gov.in/responsive/ismr_departure.php"],
        ["2026 season-end rainfall: 87% of LPA (759.4 mm)", "IMD", "2026", "Target for the 2026 test",
         "https://mausam.imd.gov.in/Forecast/marquee_data/Salient_Features_SW_MONSOON%20_2026_30_sep.pdf"],
        ["Niño 3.4 sea-surface temperature anomaly, monthly (ERSST v6)", "NOAA PSL", "1951–2026", "Model inputs (Pacific / El Niño)",
         "https://psl.noaa.gov/data/correlation/nina34.anom.data"],
        ["Oceanic Niño Index (ONI), 3-month seasons", "NOAA CPC", "1951–2026", "Model input (Mar–May); Jul–Sep used only as an El Niño label",
         "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"],
        ["Indian Ocean Dipole Mode Index (DMI), monthly (HadISST 1.1)", "NOAA PSL", "1951–2026", "Model inputs (Indian Ocean)",
         "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"],
        ["Southern Oscillation Index (SOI), monthly", "NOAA CPC (via PSL)", "1951–2026", "Model inputs (air pressure)",
         "https://psl.noaa.gov/data/correlation/soi.data"],
    ] + ([
        ["South Interior Karnataka sub-division rainfall, monthly (mm); % of this series' 1971–2017 average (726.4 mm)", "IMD via data.gov.in", "1951–2017", "Karnataka target",
         "https://data.gov.in/resource/sub-divisional-monthly-rainfall-1901-2017"],
        ["South Interior Karnataka season totals (mm), yearly reports; % of IMD normal 678.4 mm", "IMD Chennai", "2018–2025", "Karnataka target",
         "https://mausam.imd.gov.in/chennai/mcdata/sw_monsoon_2025.pdf"],
        ["South Interior Karnataka 2026: 432.9 mm vs normal 678.4 mm (−36%)", "IMD (reported by News Karnataka)", "2026", "Karnataka target",
         "https://newskarnataka.com/bengaluru/karnataka-monsoon-2026-rainfall-deficit-hits-32/21102026/"],
    ] if "sik" in RES else []), columns=["Dataset", "Organisation", "Years used", "Used as", "Link"])
    st.dataframe(src, hide_index=True, width="stretch", column_config={
        "Dataset": st.column_config.TextColumn(width="large"), "Used as": st.column_config.TextColumn(width="medium"),
        "Link": st.column_config.LinkColumn("Link", display_text="open source", width="small")})

    section(2, "The timing rule: no peeking at the future")
    st.markdown("A forecast is only honest if every input is **known before the rain falls**. All ten model inputs come from "
                "February–May; the rainfall we predict falls in June–September.")
    months = [("Feb", "#cfe1f8"), ("Mar", "#cfe1f8"), ("Apr", "#cfe1f8"), ("May", "#cfe1f8"), ("Forecast", "#191919"),
              ("Jun", "#f9d9d8"), ("Jul", "#f9d9d8"), ("Aug", "#f9d9d8"), ("Sep", "#f9d9d8")]
    st.markdown('<div class="timeline">' + "".join(
        f'<div style="background:{c};color:{"#fff" if c == "#191919" else "#191919"}">{m}</div>' for m, c in months) + "</div>"
        '<div style="display:flex;font-size:.85rem;color:#5b6470"><div style="flex:4">⬆ Ocean inputs (NOAA)</div>'
        '<div style="flex:1;text-align:center">early June</div><div style="flex:4;text-align:right">Monsoon rain we predict (IMD) ⬆</div></div>',
        unsafe_allow_html=True)
    st.caption("The El Niño / La Niña label measured in July–September is used only to colour charts and pick example years — never as an input.")

    section(3, "From raw files to the model")
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#c9d2de", fillcolor="#ffffff"];
      edge [color="#8c8c8c"];
      subgraph cluster_s { label="Sources"; fontname="Helvetica"; color="#e3e8ef";
        imd [label="IMD\\nrainfall tables", fillcolor="#f9d9d8"]; n34 [label="NOAA PSL\\nNiño 3.4", fillcolor="#cfe1f8"];
        oni [label="NOAA CPC\\nONI", fillcolor="#cfe1f8"]; dmi [label="NOAA PSL\\nDMI (IOD)", fillcolor="#cfe1f8"]; soi [label="NOAA CPC\\nSOI", fillcolor="#cfe1f8"]; }
      raw [label="raw/*.csv\\n(verified by checksum)"]; build [label="build_data.py\\nmerge by year,\\nFeb–May features"];
      ds [label="monsoon_dataset_1951_2026.csv\\n76 rows × 10 inputs + targets", fillcolor="#fff5d6"];
      train [label="model.py\\nRidge regression\\n(trained 1951–2025)"]; test [label="build_results.py\\nleave-one-year-out tests"];
      site [label="This website", fillcolor="#191919", fontcolor="#ffffff"];
      {imd n34 oni dmi soi} -> raw -> build -> ds -> train -> site; ds -> test -> site; }
    """, width="stretch")

    section(4, "Column dictionary")
    rows = [["Year", "Monsoon year", "–", "–"]]
    for f in M.FEATURES:
        name, unit, desc = M.FEATURE_INFO[f]
        rows.append([f, f"{name}: {desc}", unit, "Model input"])
    rows += [["Nino34_Feb … May, DMI_*, SOI_*", "Raw monthly readings (Jan–May) behind the inputs", "°C / index", "Building inputs"],
             ["ONI_DJF … AMJ", "Other ONI seasons, kept for reference (AMJ includes June, so it is NOT used)", "°C", "Reference only"],
             ["India_Dep_Pct", "IMD June–September departure from LPA", "%", "Target source"],
             ["India_Rain_Pct", "100 + departure: rainfall as % of LPA", "%", "Target (predicted)"],
             ["India_Rain_mm", "% × 868.6 mm (LPA 1971–2020)", "mm", "Display"],
             ["India_Category / India_Deficient", "IMD category; 1 if below 90% of LPA", "–", "Evaluation"],
             ["ONI_JAS / ENSO_During_Monsoon", "Jul–Sep ONI and El Niño/Neutral/La Niña label", "°C", "Labels only"],
             ["IOD_Phase_May", "Positive / Neutral / Negative IOD in May (±0.4 °C)", "–", "Labels only"]]
    if "sik" in RES:
        rows += [["SIK_Rain_mm / SIK_Rain_Pct", "South Interior Karnataka Jun–Sep rainfall; % of its source's normal", "mm / %", "Karnataka target"],
                 ["SIK_Normal_mm / SIK_Source", "Normal used for that year (726.4 mm for the 1951–2017 file, 678.4 mm for IMD reports) and its source", "mm", "Karnataka target"],
                 ["SIK_Deficient", "1 if 20% or more below normal (IMD sub-division rule)", "–", "Evaluation"]]
    st.dataframe(pd.DataFrame(rows, columns=["Column", "Meaning", "Unit", "Role"]), hide_index=True, width="stretch")

    section(5, "Data checks")
    n_missing = int(DF[M.FEATURES].isna().sum().sum())
    checks = [f"**{len(DF)} monsoon years** (1951–2026), **{len(M.FEATURES)} inputs each, {n_missing} missing values.**",
              "All-India rainfall for 1951–2025 matches IMD's published table exactly (75 of 75 years); 2026 is IMD's season-end figure (−12.6%).",
              "Each NOAA file was copied with a checksum (sum of all values) computed at the source and re-checked after saving.",
              "NOAA marks the newest DMI months as *preliminary*; Niño 3.4 anomalies are relative to 1981–2010 (ERSST v6).",
              "Months are never interpolated or blended: each input is a real monthly or 3-monthly value."]
    if "sik" in RES:
        checks.append("Karnataka 2018–2026: actual ÷ normal reproduces the departure printed in every IMD report.")
        checks.append("Karnataka 1951–2017 comes from a different IMD station network (average 726.4 mm in 1971–2017, vs IMD's current "
                      "normal of 678.4 mm), so every year is expressed as % of its own source's normal — the same way IMD reports departures.")
    for ch in checks:
        st.markdown(f"✅ {ch}")

    section(6, "Download the data")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Model dataset (CSV, 76 rows)", (HERE / "data" / "monsoon_dataset_1951_2026.csv").read_bytes(),
                       "monsoon_dataset_1951_2026.csv", "text/csv", width="stretch")
    with c2.expander("Raw source files"):
        for p in sorted((HERE / "raw").glob("*.csv")):
            st.download_button(p.name, p.read_bytes(), p.name, "text/csv", key=p.name)


def page_explorer():
    c = region_cfg(st.session_state.region)
    st.title("📊 Dataset Explorer")
    d = DF[DF[c["target"]].notna()].copy()
    d["Category"] = [category(v, c["key"]) for v in d[c["target"]]]
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1.2])
    yr = f1.slider("Years", int(d.Year.min()), int(d.Year.max()), (int(d.Year.min()), int(d.Year.max())))
    enso = f2.multiselect("ENSO during monsoon", ["El Niño", "Neutral", "La Niña"], default=["El Niño", "Neutral", "La Niña"])
    iod = f3.multiselect("IOD in May", ["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
    cats = sorted(d.Category.unique(), key=lambda s: ["Large deficient", "Deficient", "Below normal", "Normal", "Above normal", "Excess", "Large excess"].index(s))
    cat = f4.multiselect("Rainfall category", cats, default=cats)
    v = d[d.Year.between(*yr) & d.ENSO_During_Monsoon.isin(enso) & d.IOD_Phase_May.isin(iod) & d.Category.isin(cat)]
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Years shown", len(v))
    kpi(k2, "Average rainfall", f"{v[c['target']].mean():.1f}%" if len(v) else "–")
    kpi(k3, "Deficient years", int(v[c["deficit"]].sum()))
    kpi(k4, "Driest year", f"{int(v.loc[v[c['target']].idxmin(), 'Year'])}" if len(v) else "–", f"{v[c['target']].min():.1f}% of normal" if len(v) else None)
    if not len(v):
        st.info("No years match these filters.")
        return
    st.plotly_chart(rain_bars(v, c, title=f"{c['name']} June–September rainfall"), width="stretch")

    st.subheader("How does one ocean signal relate to rainfall?")
    a, b = st.columns([1, 2.2])
    feat = a.selectbox("Ocean signal (x-axis)", M.FEATURES, index=M.FEATURES.index("Nino34_Feb_May_Tr"), format_func=label)
    a.caption(M.FEATURE_INFO[feat][2])
    r = np.corrcoef(v[feat], v[c["target"]])[0, 1] if len(v) > 2 else np.nan
    kpi(a, "Correlation r (filtered years)", f"{r:+.2f}")
    a.caption("r runs from −1 to +1. Negative means: higher signal → less rain.")
    fig = go.Figure()
    for ph in ["La Niña", "Neutral", "El Niño"]:
        s = v[v.ENSO_During_Monsoon == ph]
        fig.add_trace(go.Scatter(x=s[feat], y=s[c["target"]], mode="markers", name=f"{ph} during monsoon",
                                 marker=dict(size=10, color=ENSO_COLORS[ph], line=dict(color="#fff", width=2)),
                                 customdata=s.Year, hovertemplate="<b>%{customdata}</b><br>x = %{x:.2f}<br>rain = %{y:.1f}%<extra></extra>"))
    if len(v) > 2:
        k, b0 = np.polyfit(v[feat], v[c["target"]], 1)
        xs = np.linspace(v[feat].min(), v[feat].max(), 20)
        fig.add_trace(go.Scatter(x=xs, y=k * xs + b0, mode="lines", line=dict(color=INK, width=2, dash="dot"), name="Straight-line trend", hoverinfo="skip"))
    fig.add_hline(y=c["line"], line=dict(color=DRY, dash="dash", width=1))
    b.plotly_chart(style(fig, 420).update_layout(xaxis_title=f"{label(feat)} ({M.FEATURE_INFO[feat][1]})", yaxis_title=c["unit"]), width="stretch")

    st.subheader("All ten inputs at a glance (1951–2025)")
    h = DF[(DF.Year <= 2025) & DF[c["target"]].notna()]
    cors = pd.Series({f: np.corrcoef(h[f], h[c["target"]])[0, 1] for f in M.FEATURES}).sort_values()
    fig = go.Figure(go.Bar(x=cors.values, y=[label(f) for f in cors.index], orientation="h",
                           marker_color=[WET if x > 0 else DRY for x in cors.values], hovertemplate="%{y}: r = %{x:+.2f}<extra></extra>"))
    st.plotly_chart(style(fig, 360, False).update_layout(xaxis_title="Correlation with rainfall (r)", title="Blue: more of it → more rain · Red: more of it → less rain"),
                    width="stretch")

    st.subheader("Data table")
    show = ["Year"] + M.FEATURES + [c["target"], "Category", "ENSO_During_Monsoon", "IOD_Phase_May"]
    st.dataframe(v[show], hide_index=True, width="stretch", height=360)
    st.download_button("⬇️ Download these rows (CSV)", v[show].to_csv(index=False).encode(), "monsoon_filtered.csv", "text/csv")


def page_algorithm():
    c = region_cfg(st.session_state.region)
    R = RES[c["key"]]
    fm = R["final_model"]
    st.title("🧮 Algorithm")
    sik_warning(c)
    st.markdown(f"**Multi-ocean Ridge regression · trained on {fm['years'][0]}–{fm['years'][1]} ({fm['n']} monsoons) · deterministic.** "
                f"Target: {c['name']} June–September rainfall, {c['unit']}.")

    section(1, "The model")
    st.latex(r"z_j = \frac{x_j - \mu_j}{\sigma_j} \qquad \text{(standardise each ocean signal)}")
    st.latex(r"\hat{R} = b + \sum_{j=1}^{10} \beta_j \, z_j \qquad \text{(forecast rainfall, \% of normal)}")
    st.latex(rf"\text{{risk}} = \Phi\!\left(\frac{{{c['line']:.0f} - \hat{{R}}}}{{s}}\right) \qquad \text{{(chance of a deficient monsoon)}}")
    st.latex(r"\min_{\beta}\; \sum_{t}\big(R_t - b - \textstyle\sum_j \beta_j z_{tj}\big)^2 + \alpha \sum_j \beta_j^2 \qquad \text{(how the weights are learned)}")
    legend = pd.DataFrame([
        ["x_j", "the j-th ocean signal at the end of May (10 signals)"],
        ["μ_j, σ_j", "average and spread of that signal over the training years"],
        ["z_j", "how unusual the signal is, in standard deviations"],
        ["β_j", "learned weight: rainfall change (% points) per 1 standard deviation of the signal"],
        ["b", f"intercept = average rainfall of the training years ({fm['intercept']:.2f}%)"],
        ["R̂", "forecast rainfall, % of normal"],
        ["s", f"typical error of the model on years it has not seen (leave-one-year-out RMSE = {fm['sigma']:.2f} pts)"],
        ["Φ", "standard normal cumulative distribution (area under the bell curve)"],
        ["α", f"Ridge penalty = {fm['alpha']:.0f}: shrinks weights so the model cannot over-fit 75 years"],
    ], columns=["Symbol", "Meaning"])
    st.dataframe(legend, hide_index=True, width="stretch")
    if c["key"] == "india":
        st.markdown("**IMD category rule:** below 90% → Deficient · 90–95% → Below normal · 96–104% → Normal · 105–110% → Above normal · above 110% → Excess.")
    else:
        st.markdown("**IMD sub-division rule:** −60% or less → Large deficient · −59 to −20% → Deficient · −19 to +19% → Normal · +20 to +59% → Excess · +60% or more → Large excess.")
    lv = " · ".join(f"{pill(n, LEVEL_COLORS[n])} below {u}%" if u <= 100 else f"{pill(n, LEVEL_COLORS[n])} 35% and above" for u, n in M.RISK_LEVELS)
    st.markdown(f"**Risk level rule:** {lv}. A usual year carries about {R['base_rate']:.0f}% risk.", unsafe_allow_html=True)

    section(2, "Inputs (feature engineering)")
    formulas = {"ONI_MAM": "NOAA ONI for the Mar–Apr–May season", "Nino34_May": "Niño 3.4 anomaly in May",
                "Nino34_MAM_Mean": "(Mar + Apr + May) ÷ 3", "Nino34_Feb_May_Tr": "May − Feb",
                "DMI_May": "DMI in May", "DMI_MAM_Mean": "(Mar + Apr + May) ÷ 3", "DMI_Feb_May_Tr": "May − Feb",
                "SOI_May": "SOI in May", "SOI_MAM_Mean": "(Mar + Apr + May) ÷ 3", "SOI_Feb_May_Tr": "May − Feb"}
    st.dataframe(pd.DataFrame([[label(f), formulas[f], M.FEATURE_INFO[f][1], M.FEATURE_INFO[f][2]] for f in M.FEATURES],
                              columns=["Input", "Formula", "Unit", "Why it matters"]), hide_index=True, width="stretch")
    st.caption("Trends matter: a Pacific that is warming fast between February and May usually means an El Niño is building, which tends to weaken the monsoon.")

    section(3, "Parameters learned from the data")
    p = pd.DataFrame({"Input": [label(f) for f in M.FEATURES], "μ (mean)": fm["mean"], "σ (spread)": fm["std"], "β (weight, % pts)": fm["coef"]})
    a, b = st.columns([1.15, 1])
    a.dataframe(p.style.format({"μ (mean)": "{:+.3f}", "σ (spread)": "{:.3f}", "β (weight, % pts)": "{:+.2f}"}), hide_index=True, width="stretch")
    a.markdown(f"b = **{fm['intercept']:.2f}** · s = **{fm['sigma']:.2f}** · α = **{fm['alpha']:.0f}** · n = **{fm['n']}** years")
    order = np.argsort(np.abs(fm["coef"]))
    fig = go.Figure(go.Bar(x=np.array(fm["coef"])[order], y=[label(M.FEATURES[i]) for i in order], orientation="h",
                           marker_color=[WET if fm["coef"][i] > 0 else DRY for i in order], hovertemplate="%{y}: β = %{x:+.2f}<extra></extra>"))
    b.plotly_chart(style(fig, 380, False).update_layout(title="Weights β (per 1 standard deviation)", xaxis_title="% points of rainfall"), width="stretch")
    st.caption("Signals that move together (May value, spring mean, ONI) share their effect, so look at groups rather than single weights. "
               "The 'Explain a Year' page adds the pushes up by group.")

    section(4, "Flowchart")
    st.graphviz_chart(f"""
    digraph F {{ bgcolor="transparent"; nodesep=0.35; ranksep=0.35;
      node [fontname="Helvetica", fontsize=12, style="rounded,filled", fillcolor="#ffffff", color="#c9d2de", shape=box, margin="0.15,0.06"];
      edge [color="#8c8c8c", fontname="Helvetica", fontsize=10];
      s [label="Start: early June", shape=oval, fillcolor="#191919", fontcolor="#ffffff"];
      a [label="Download Feb–May readings\\nNOAA: Niño 3.4, ONI, DMI, SOI"];
      q [label="All 10 inputs\\navailable?", shape=diamond, fillcolor="#fff5d6"];
      w [label="Wait for NOAA's\\nmonthly update"];
      b [label="Build features\\nMay · Mar–May mean · Feb→May trend"];
      c [label="Standardise\\nz = (x − μ) / σ"];
      d [label="Forecast\\nR̂ = b + Σ βz"];
      e [label="Drought risk\\nΦ(({c['line']:.0f} − R̂) / s)"];
      f [label="Category + risk level"];
      g [label="After September: compare\\nwith IMD, add year, retrain", fillcolor="#f4f7fb"];
      {{rank=same; s; a; q; w}} {{rank=same; b; c; d}} {{rank=same; e; f; g}}
      s -> b -> e [style=invis, weight=10];
      s -> a -> q; q -> w [label="no"]; w -> a [constraint=false]; q -> b [label="yes", constraint=false]; b -> c -> d; d -> e [constraint=false]; e -> f -> g; }}
    """, width="stretch")

    section(5, "Pseudocode")
    st.code(f"""function train(years):                         # years = 1951 … 2025
    X ← 10 ocean inputs per year;  R ← rainfall % per year
    μ, σ ← mean and spread of each input column
    Z ← (X − μ) / σ
    b, β ← argmin Σ (R − b − Z·β)² + {fm['alpha']:.0f}·Σ β²      # Ridge regression
    s ← RMSE of leave-one-year-out forecasts       # honest typical error
    return μ, σ, b, β, s

function forecast(x, model):                   # x = this year's 10 inputs
    z ← (x − μ) / σ
    push ← β × z                                 # one number per input
    R̂ ← b + sum(push)
    risk ← Φ(({c['line']:.0f} − R̂) / s)
    return R̂, risk, IMD_category(R̂), level(risk)

# Time: training O(n·k²), forecast O(k)  with n = 75 years, k = 10 inputs → instant""", language="python")

    section(6, "Training and testing")
    st.markdown("""
- **Leave-one-year-out:** for each of the 75 years, the model is trained on the other 74 and asked to forecast the missing one. 75 fair tests, no year ever grades itself.
- **Time split:** trained only on 1951–2010, then tested on 2011–2025, the way a forecaster would really use it.
- **True forecast:** trained on 1951–2025 and tested on 2026, a year it had never seen.
- **Why Ridge?** With only 75 monsoons, flexible models (Random Forest, XGBoost, neural networks) learn noise. Ridge's penalty α keeps the weights small. See *Model Comparison* for the evidence.""")
    st.graphviz_chart("""
    digraph L { rankdir=LR; bgcolor="transparent"; node [shape=box, style="filled", fontname="Helvetica", fontsize=10, color="#ffffff", width=0.5];
      t1 [label="1951", fillcolor="#cfe1f8"]; t2 [label="1952", fillcolor="#cfe1f8"]; t3 [label="…", fillcolor="#cfe1f8"];
      h [label="held-out\\nyear", fillcolor="#c93a3b", fontcolor="#ffffff"]; t4 [label="…", fillcolor="#cfe1f8"]; t5 [label="2025", fillcolor="#cfe1f8"];
      t1 -> t2 -> t3 -> h -> t4 -> t5 [style=invis]; }
    """, width="content")
    st.caption("Blue = training years, red = the year being forecast. Repeat for every year.")

    section(7, "Run it live")
    st.markdown("Pick a year and watch each step of the algorithm execute. For every past year the weights are learned **without** that year, "
                "so each run is a fair test.")
    params = {int(k): v for k, v in R["loo_params"].items()}
    rows = []
    for _, r in DF[DF[c["target"]].notna() | (DF.Year == 2026)].iterrows():
        y = int(r.Year)
        if y not in params:
            continue
        rows.append({"Year": y, **{f: float(r[f]) for f in M.FEATURES}, "actual": None if pd.isna(r[c["target"]]) else float(r[c["target"]]), "p": params[y]})
    data = {"features": M.FEATURES, "labels": [label(f) for f in M.FEATURES], "rows": rows, "line": c["line"],
            "risk_levels": M.RISK_LEVELS, "default_year": 2026, "train_end": 2025, "region": c["key"]}
    html = (HERE / "components" / "run_live.html").read_text().replace("__DATA__", json.dumps(data))
    if hasattr(st, "iframe"):
        st.iframe(html, height=800)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=800, scrolling=True)

    section(8, "Limitations")
    st.markdown(f"""
- **Modest skill.** On unseen years the forecast error is about ±{fm['sigma']:.0f} percentage points, and the correlation with reality is r ≈ {R['scores'][M.MAIN_MODEL]['Correlation r']}. It beats "always normal", but the monsoon also depends on things not in this model (Eurasian snow, Atlantic, intra-seasonal weather).
- **The Indian Ocean often decides late.** In 1997 a strong positive IOD developed from July and rescued the monsoon despite a huge El Niño; at the end of May it was not yet visible, so the model expected a drought.
- **75 data points.** Small samples make complex models unreliable, which is why a simple linear model is used.
- **Drought risk is a probability.** A 48% risk means "about one in two", not "certain".""")


def scenario_values(name):
    """Monthly Feb-May values for each index for a preset or a real year."""
    presets = {
        "Average year (all signals neutral)": ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]),
        "El Niño building fast (Pacific warming)": ([-0.2, 0.2, 0.6, 1.1], [0, 0, 0, 0], [0.5, 0, -1.0, -1.5]),
        "La Niña building (Pacific cooling)": ([0.3, 0.0, -0.4, -0.8], [0, 0, 0, 0], [-0.5, 0.2, 1.0, 1.5]),
        "Positive Indian Ocean Dipole": ([0, 0, 0, 0], [0.2, 0.3, 0.5, 0.6], [0, 0, 0, 0]),
        "El Niño + positive IOD": ([-0.2, 0.2, 0.6, 1.1], [0.2, 0.3, 0.5, 0.6], [0.5, 0, -1.0, -1.5]),
    }
    if name in presets:
        return presets[name]
    r = DF[DF.Year == int(name)].iloc[0]
    return tuple([float(r[f"{p}_{m}"]) for m in ("Feb", "Mar", "Apr", "May")] for p in ("Nino34", "DMI", "SOI"))


def page_whatif():
    c = region_cfg(st.session_state.region)
    mm = main_model(c["key"])
    st.title("🎛️ What-if Predictor")
    sik_warning(c)
    st.markdown("Set the February–May ocean readings yourself and see what the model forecasts. Start from a real year or a scenario, then move the sliders.")
    opts = ["2026", "1997", "2015", "2009", "2002", "1988"] + [
        "Average year (all signals neutral)", "El Niño building fast (Pacific warming)", "La Niña building (Pacific cooling)",
        "Positive Indian Ocean Dipole", "El Niño + positive IOD"] + [str(y) for y in range(2025, 1950, -1) if str(y) not in ("1997", "2015", "2009", "2002", "1988")]

    def apply_base():
        n, d, s = scenario_values(st.session_state.wi_base)
        for i, m in enumerate(("Feb", "Mar", "Apr", "May")):
            st.session_state[f"n_{m}"], st.session_state[f"d_{m}"], st.session_state[f"s_{m}"] = round(n[i], 2), round(d[i], 2), round(s[i], 1)
    if "wi_base" not in st.session_state:
        st.session_state.wi_base = "2026"
        apply_base()
    st.selectbox("Start from", opts, key="wi_base", on_change=apply_base,
                 help="Real years load NOAA's actual readings. Scenarios are made-up examples.")

    cols = st.columns(3)
    heads = [("🌊 Pacific — Niño 3.4 (°C)", "n", -3.0, 3.0, 0.05), ("🌏 Indian Ocean — IOD / DMI (°C)", "d", -1.5, 1.5, 0.05), ("🌬️ Air pressure — SOI", "s", -6.0, 6.0, 0.1)]
    for col, (h, k, lo, hi, step) in zip(cols, heads):
        with col:
            st.markdown(f"**{h}**")
            for m in ("Feb", "Mar", "Apr", "May"):
                st.slider(m, lo, hi, step=step, key=f"{k}_{m}")
    n = [st.session_state[f"n_{m}"] for m in ("Feb", "Mar", "Apr", "May")]
    d = [st.session_state[f"d_{m}"] for m in ("Feb", "Mar", "Apr", "May")]
    s = [st.session_state[f"s_{m}"] for m in ("Feb", "Mar", "Apr", "May")]
    x = {"ONI_MAM": np.mean(n[1:]), "Nino34_May": n[3], "Nino34_MAM_Mean": np.mean(n[1:]), "Nino34_Feb_May_Tr": n[3] - n[0],
         "DMI_May": d[3], "DMI_MAM_Mean": np.mean(d[1:]), "DMI_Feb_May_Tr": d[3] - d[0],
         "SOI_May": s[3], "SOI_MAM_Mean": np.mean(s[1:]), "SOI_Feb_May_Tr": s[3] - s[0]}
    base = st.session_state.wi_base
    if base.isdigit():
        x["ONI_MAM"] = float(DF.loc[DF.Year == int(base), "ONI_MAM"].iloc[0]) if np.isclose(np.mean(n[1:]), DF.loc[DF.Year == int(base), "Nino34_MAM_Mean"].iloc[0], atol=1e-6) else x["ONI_MAM"]
    e = mm.explain(x)
    st.divider()
    a, b, g = st.columns([1, 1, 1.2])
    kpi(a, "Forecast rainfall", f"{e['pred']:.1f}%", category(e["pred"], c["key"]), delta_color="off")
    a.caption(c["unit"])
    kpi(b, "Drought risk", f"{e['risk']:.0f}%", f"{e['level']} risk", delta_color="off")
    b.markdown(pill(e["level"] + " risk", LEVEL_COLORS[e["level"]]), unsafe_allow_html=True)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=e["risk"], number=dict(suffix="%"),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=INK, thickness=0.25),
                                            steps=[dict(range=[0, 10], color="#c9f0cf"), dict(range=[10, 20], color="#e6e6e6"),
                                                   dict(range=[20, 35], color="#fde6b0"), dict(range=[35, 100], color="#f6c6c6")])))
    g.plotly_chart(style(fig, 200, False).update_layout(margin=dict(t=20, b=0, l=35, r=35), title=None), width="stretch")

    st.subheader("Where the forecast comes from")
    contrib = pd.Series(e["contrib"], index=[label(f) for f in M.FEATURES])
    wf = go.Figure(go.Waterfall(orientation="v", measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
                                x=["Average year"] + list(contrib.index) + ["Forecast"], y=[mm.intercept] + list(contrib.values) + [0],
                                increasing=dict(marker=dict(color=WET)), decreasing=dict(marker=dict(color=DRY)),
                                totals=dict(marker=dict(color=INK)), connector=dict(line=dict(color="#c9d2de")),
                                texttemplate="%{delta:+.1f}", textposition="outside", hovertemplate="%{x}: %{y:+.2f}<extra></extra>"))
    wf.add_hline(y=c["line"], line=dict(color=DRY, dash="dash", width=1))
    st.plotly_chart(style(wf, 430, False).update_layout(yaxis_title="% of normal", yaxis_range=[min(70, e["pred"] - 8), max(115, e["pred"] + 8)]), width="stretch")
    st.caption("Blue steps push towards more rain, red towards less. Start: the average training year. End: the forecast.")

    st.subheader("Most similar real years")
    hist = DF[(DF.Year <= 2026) & DF[c["target"]].notna()].copy()
    Z = (hist[M.FEATURES].values - mm.mean) / mm.std
    dist = np.sqrt(((Z - e["z"]) ** 2).sum(axis=1))
    hist["Similarity distance"] = dist.round(2)
    if base.isdigit():
        hist = hist[hist.Year != int(base)]
    near = hist.nsmallest(5, "Similarity distance")
    near["Actual rainfall"] = near[c["target"]].map(lambda v: f"{v:.1f}%")
    near["Category"] = [category(v, c["key"]) for v in near[c["target"]]]
    st.dataframe(near[["Year", "Similarity distance", "Actual rainfall", "Category", "ENSO_During_Monsoon"]], hide_index=True, width="stretch")
    st.caption("Years whose ten standardised ocean signals are closest to your settings. Their real outcomes show how much the monsoon can vary for similar oceans.")


def page_compare():
    c = region_cfg(st.session_state.region)
    R = RES[c["key"]]
    st.title("🏆 Model Comparison")
    sik_warning(c)
    st.markdown(f"Six models, each tested **year by year on monsoons it never saw** (leave-one-year-out, {R['years'][0]}–{R['years'][-1]}). "
                f"Target: {c['name']} rainfall.")
    sc = pd.DataFrame(R["scores"]).T
    sc.index.name = "Model"
    sc = sc.reset_index()
    sc["Right direction (%)"] = sc["Right direction (%)"].map(lambda v: "–" if v is None or pd.isna(v) else f"{v:.0f}")
    st.dataframe(sc.style.apply(lambda r: ["background-color: #e6f0fc; font-weight: 600" if r.Model == M.MAIN_MODEL else ""] * len(r), axis=1)
                 .format({"RMSE (% pts)": "{:.2f}", "MAE (% pts)": "{:.2f}", "Correlation r": "{:.2f}", "Skill vs climatology (%)": "{:+.1f}",
                          }),
                 hide_index=True, width="stretch")
    with st.expander("What do these columns mean?"):
        st.markdown("""
- **RMSE / MAE:** typical size of the forecast error in percentage points (lower is better).
- **Correlation r:** do forecasts go up and down with reality? 0 = no relation, 1 = perfect.
- **Skill vs climatology:** improvement over always saying "100%, normal". Negative = worse than doing nothing.
- **Right direction:** how often the forecast was on the correct side of 100% (wetter or drier than normal).
- **Droughts caught:** deficient years where the forecast itself was below the deficient line.""")
    a, b = st.columns(2)
    order = sc.sort_values("RMSE (% pts)", ascending=False)
    fig = go.Figure(go.Bar(x=order["RMSE (% pts)"], y=order.Model, orientation="h",
                           marker_color=[WET if m == M.MAIN_MODEL else "#b8c2cf" for m in order.Model],
                           text=[f"{v:.2f}" for v in order["RMSE (% pts)"]], textposition="outside", hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=R["scores"]["Climatology (always 100%)"]["RMSE (% pts)"], line=dict(color=INK2, dash="dot"),
                  annotation_text="always 'normal'", annotation_position="top")
    a.plotly_chart(style(fig, 340, False).update_layout(title="Forecast error (RMSE, lower = better)", xaxis_title="% points"), width="stretch")
    f26 = R["forecast_2026"]
    om = pd.Series(f26["other_models"])
    fig = go.Figure(go.Bar(x=om.values, y=om.index, orientation="h", marker_color=[WET if m == M.MAIN_MODEL else "#b8c2cf" for m in om.index],
                           text=[f"{v:.1f}%" for v in om.values], textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    if f26["actual"] is not None:
        fig.add_vline(x=f26["actual"], line=dict(color=DRY, width=2), annotation_text=f"actual {f26['actual']}%", annotation_position="top")
    b.plotly_chart(style(fig, 340, False).update_layout(title="2026 forecast by each model (trained on 1951–2025)", xaxis_title="% of normal",
                                                        xaxis_range=[min(om.min(), f26["actual"] or 100) - 8, max(om.max(), 100) + 6]), width="stretch")

    st.subheader("Forecast vs reality, year by year")
    pick = st.multiselect("Models to draw", list(R["loocv_pred"].keys()), default=[M.MAIN_MODEL], max_selections=3)
    fig = go.Figure(go.Scatter(x=R["years"], y=R["actual"], mode="lines+markers", name="Actual (IMD)", line=dict(color=INK, width=2), marker=dict(size=5)))
    for col, m in zip([WET, ORANGE, "#00b894"], pick):
        fig.add_trace(go.Scatter(x=R["years"], y=R["loocv_pred"][m], mode="lines", name=m, line=dict(color=col, width=2)))
    fig.add_hline(y=c["line"], line=dict(color=DRY, dash="dash", width=1))
    st.plotly_chart(style(fig, 380).update_layout(yaxis_title=c["unit"]), width="stretch")

    st.subheader("Drought warnings")
    st.markdown(f"A deficient monsoon happens in about **{R['base_rate']:.0f}%** of years. Which method warns best?")
    w = pd.DataFrame(R["warning_scores"]).T.reset_index().rename(columns={"index": "Method"})
    st.dataframe(w[["Method", "Warning rule", "Droughts caught (hit rate)", "False alarms", "Accuracy (%)", "ROC AUC", "Brier score (lower = better)"]],
                 hide_index=True, width="stretch")
    st.caption("ROC AUC: 0.5 = no better than chance, 1 = perfect ranking of drought years. Brier score: accuracy of the probabilities themselves; "
               "only the main model beats the plain base rate.")
    rel = pd.DataFrame(R["reliability"])
    a, b = st.columns([1, 1.2])
    a.dataframe(rel, hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=rel["Risk level"], y=[int(s[:-1]) if s != "–" else 0 for s in rel["Drought rate"]],
                           marker_color=[LEVEL_COLORS[n] for n in rel["Risk level"]], text=rel["Drought rate"], textposition="outside",
                           customdata=rel["Years"], hovertemplate="%{x}: %{y}% of %{customdata} years were deficient<extra></extra>"))
    fig.add_hline(y=R["base_rate"], line=dict(color=INK2, dash="dot"), annotation_text="usual rate")
    b.plotly_chart(style(fig, 280, False).update_layout(title="When the model said…, droughts actually happened in…", yaxis_title="% of years", yaxis_range=[0, 60]), width="stretch")

    st.subheader("Time-split test: trained on 1951–2010, tested on 2011–2025")
    ts = R["time_split"]
    tsd = pd.DataFrame({m: {k: v for k, v in s.items() if k != "pred"} for m, s in ts.items() if not m.startswith("_")}).T
    tsd.index.name = "Model"
    st.dataframe(tsd.reset_index().style.format({"RMSE (% pts)": "{:.2f}", "Correlation r": "{:.2f}"}), hide_index=True, width="stretch")
    st.caption("Only 15 test years, so this ranking is much noisier than the 75-year test above.")

    st.subheader("El Niño monsoons")
    el = DF[(DF.ENSO_During_Monsoon == "El Niño") & DF[c["target"]].notna()]
    yrs = R["years"]
    rows = []
    for _, r in el.iterrows():
        y = int(r.Year)
        if y in yrs:
            i = yrs.index(y)
            pr, rk, enso = R["main_pred"][i], R["main_risk"][i], R["loocv_pred"]["ENSO-only linear"][i]
        elif y == 2026:
            pr, rk, enso = f26["pred"], f26["risk"], f26["other_models"]["ENSO-only linear"]
        else:
            continue
        act = float(r[c["target"]])
        drought = act < c["line"]
        verdict = ("✅ warned" if rk >= 20 else "❌ missed") if drought else ("⚠️ false alarm" if rk >= 20 else "✅ no drought, no warning")
        rows.append([y, r.ONI_JAS, r.Nino34_May, r.DMI_May, act, enso, pr, rk, verdict])
    t = pd.DataFrame(rows, columns=["Year", "Jul–Sep ONI", "May Niño 3.4", "May IOD", "Actual %", "ENSO-only forecast %", "Main model forecast %", "Drought risk %", "Verdict"])
    st.dataframe(t.style.format({"Jul–Sep ONI": "{:+.2f}", "May Niño 3.4": "{:+.2f}", "May IOD": "{:+.2f}", "Actual %": "{:.1f}",
                                 "ENSO-only forecast %": "{:.1f}", "Main model forecast %": "{:.1f}", "Drought risk %": "{:.0f}"}),
                 hide_index=True, width="stretch")
    st.caption("Every forecast here was made with that year left out of training (2026: trained on 1951–2025). "
               "El Niño label from July–September ONI, known only after the season.")

    st.subheader("What we learned")
    best = sc.sort_values("RMSE (% pts)").iloc[0].Model
    tsb = min((m for m in ts if not m.startswith("_")), key=lambda m: ts[m]["RMSE (% pts)"])
    st.markdown(f"""
- **Over all 75 years, the simple model is the most reliable.** {best} has the lowest leave-one-year-out error. Random Forest, XGBoost and the neural network barely beat "always normal" over the full record. With so few monsoons, flexible models tend to memorise noise.
- **But the short 2011–2025 test tells a different story.** There, {tsb} did best and Ridge was mid-table. Fifteen years is too few to separate the models with confidence, so we chose the model by the longer test, and we report both.
- **Using several ocean signals helps over the long record.** Ridge with Indian Ocean and air-pressure signals beats the El Niño-only model over 75 years, though not in the last 15.
- **Risk is more useful than a single number.** When the model said "Elevated", droughts happened {R['reliability'][2]['Drought rate']} of the time, against about {R['base_rate']:.0f}% normally.
- **2026, the true test:** Ridge forecast {f26['pred']}% (actual {f26['actual']}%), the closest of the six models.""" if c["key"] == "india" else f"""
- **No skill for this region.** {best} has the lowest leave-one-year-out error: none of the ocean-based models beats saying "normal" every year.
- **Why?** South Interior Karnataka gets rain from both the monsoon and local systems, and its year-to-year swings (±18 points) are about twice as large as India's. End-of-May Pacific and Indian Ocean signals explain little of that.
- **2026:** the model gave {f26['pred']}% with a {f26['risk']:.0f}% deficit risk ("{f26['level']}"); the real value was {f26['actual']}%. It sensed danger but badly underestimated the drought.
- **Lesson for the project:** a model that works for all-India rainfall does not automatically work for one region. Regional forecasts need regional inputs (local winds, soil moisture, the Western Ghats).""")


@st.cache_data(show_spinner="Computing SHAP values…")
def shap_for(key, year, which):
    import shap
    c = region_cfg(key)
    train = DF[(DF.Year <= 2025) & (DF.Year != year) & DF[c["target"]].notna()]
    row = DF[DF.Year == year]
    if which == "Ridge (main model)":
        mm = M.MainModel(train, c["target"], c["line"])
        Ztr = (train[M.FEATURES].values - mm.mean) / mm.std
        z = (row[M.FEATURES].values - mm.mean) / mm.std
        ex = shap.LinearExplainer(mm.pipe[-1], Ztr)
        sv = ex.shap_values(z)[0]
        base, pred = float(np.ravel(ex.expected_value)[0]), float(mm.pipe.predict(row[M.FEATURES].values)[0])
    else:
        rf = M.make_regressors()["Random Forest"][1].fit(train[M.FEATURES].values, train[c["target"]].values)
        ex = shap.TreeExplainer(rf)
        sv = ex.shap_values(row[M.FEATURES].values)[0]
        base, pred = float(np.ravel(ex.expected_value)[0]), float(rf.predict(row[M.FEATURES].values)[0])
    return [float(v) for v in sv], base, pred


def page_explain():
    c = region_cfg(st.session_state.region)
    st.title("🔍 Explain a Year (SHAP)")
    sik_warning(c)
    st.markdown("**SHAP values** split a forecast into one push per ocean signal: *forecast = average year + Σ pushes*. "
                "The model is retrained **without** the chosen year, so this is what it would really have said.")
    years = [int(y) for y in DF[(DF[c["target"]].notna()) | (DF.Year == 2026)].Year][::-1]
    a, b, d = st.columns([1, 1, 1.4])
    year = a.selectbox("Year", years, index=years.index(2026))
    which = b.radio("Model", ["Ridge (main model)", "Random Forest"], horizontal=True)
    compare = d.selectbox("Compare with (optional)", ["—"] + [y for y in years if y != year], index=([y for y in years if y != year].index(1997) + 1) if year != 1997 else 0)
    sv, base, pred = shap_for(c["key"], year, which)
    act = DF.loc[DF.Year == year, c["target"]].iloc[0]
    k1, k2, k3 = st.columns(3)
    kpi(k1, "Average year (base value)", f"{base:.1f}%")
    kpi(k2, "Forecast", f"{pred:.1f}%", f"{pred - base:+.1f} from all pushes", delta_color="off")
    kpi(k3, "Actual (IMD)", "–" if pd.isna(act) else f"{act:.1f}%", "" if pd.isna(act) else category(act, c["key"]), delta_color="off")

    s = pd.Series(sv, index=[label(f) for f in M.FEATURES])
    s = s.reindex(s.abs().sort_values().index)
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=[WET if v > 0 else DRY for v in s.values],
                           text=[f"{v:+.1f}" for v in s.values], textposition="outside", hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
    st.plotly_chart(style(fig, 400, False).update_layout(title=f"{year}: push of each ocean signal on the forecast ({which})", xaxis_title="% points of rainfall"), width="stretch")
    top = s.reindex(s.abs().sort_values(ascending=False).index)
    up, down = top[top > 0], top[top < 0]
    st.markdown(f"**In words:** the model started from {base:.1f}%. "
                + (f"The biggest push **down** was *{down.index[0]}* ({down.iloc[0]:+.1f} pts). " if len(down) else "")
                + (f"The biggest push **up** was *{up.index[0]}* ({up.iloc[0]:+.1f} pts). " if len(up) else "")
                + f"Together they give {pred:.1f}%.")

    def grouped(vals):
        m = dict(zip(M.FEATURES, vals))
        return pd.Series({g: sum(m[f] for f in fs) for g, fs in M.GROUPS.items()})
    g1 = grouped(sv)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=list(g1.index), x=g1.values, orientation="h", name=str(year), marker_color=WET,
                         text=[f"{v:+.1f}" for v in g1.values], textposition="outside"))
    if compare != "—":
        sv2, base2, pred2 = shap_for(c["key"], int(compare), which)
        g2 = grouped(sv2)
        fig.add_trace(go.Bar(y=list(g2.index), x=g2.values, orientation="h", name=str(compare), marker_color=ORANGE,
                             text=[f"{v:+.1f}" for v in g2.values], textposition="outside"))
        act2 = DF.loc[DF.Year == int(compare), c["target"]].iloc[0]
        st.caption(f"{compare}: forecast {pred2:.1f}% · actual {'–' if pd.isna(act2) else f'{act2:.1f}%'}")
    fig.add_vline(x=0, line=dict(color=INK2, width=1))
    st.plotly_chart(style(fig, 330).update_layout(barmode="group", title="Pushes added up by ocean group", xaxis_title="% points of rainfall"), width="stretch")
    if {year, compare} == {1997, 2026} or {year, compare} == {"1997", 2026}:
        st.markdown('<div class="note">1997 and 2026 both had a strengthening El Niño at the end of May, and the model saw both as risky. '
                    'In 1997 a strong positive Indian Ocean Dipole developed from July and kept rainfall normal; in 2026 it did not arrive in time. '
                    'This late-season IOD is the main thing an end-of-May forecast cannot see.</div>', unsafe_allow_html=True)

    st.subheader("Which signals matter most overall?")
    imp = {}
    for y in [y for y in years if y <= 2025][::5][:15]:
        v, _, _ = shap_for(c["key"], y, which)
        for f, val in zip(M.FEATURES, v):
            imp.setdefault(label(f), []).append(abs(val))
    imp = pd.Series({k: np.mean(v) for k, v in imp.items()}).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=WET, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    st.plotly_chart(style(fig, 360, False).update_layout(title="Average size of each push (mean |SHAP|, sample of 15 years)", xaxis_title="% points"), width="stretch")


# ============================================================================= navigation
PAGES = {
    page_home: st.Page(page_home, title="Overview", icon="🏠", default=True, url_path="overview"),
    page_database: st.Page(page_database, title="Database", icon="🗄️", url_path="database"),
    page_explorer: st.Page(page_explorer, title="Dataset Explorer", icon="📊", url_path="explorer"),
    page_algorithm: st.Page(page_algorithm, title="Algorithm", icon="🧮", url_path="algorithm"),
    page_whatif: st.Page(page_whatif, title="What-if Predictor", icon="🎛️", url_path="what-if"),
    page_compare: st.Page(page_compare, title="Model Comparison", icon="🏆", url_path="comparison"),
    page_explain: st.Page(page_explain, title="Explain a Year", icon="🔍", url_path="explain"),
}
nav = st.navigation({"Project": [PAGES[page_home], PAGES[page_database], PAGES[page_explorer]],
                     "Model": [PAGES[page_algorithm], PAGES[page_whatif], PAGES[page_compare], PAGES[page_explain]]})
with st.sidebar:
    if "region" not in st.session_state:
        st.session_state.region = "india"
    if len(REGIONS) > 1:
        st.radio("Region", list(REGIONS.values()), format_func=lambda k: {v: n for n, v in REGIONS.items()}[k], key="region")
    st.caption("Data: NOAA (ocean signals) and IMD (rainfall), 1951–2026.")
nav.run()
