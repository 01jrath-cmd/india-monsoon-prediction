"""Generate notebook/monsoon_prediction_real_data.ipynb (self-contained Colab notebook)."""
import nbformat as nbf

REPO_RAW = "https://raw.githubusercontent.com/01jrath-cmd/india-monsoon-prediction/main"
nb = nbf.v4.new_notebook()
C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t))


def code(t):
    C.append(nbf.v4.new_code_cell(t))


md("""# India's Monsoon Rainfall Prediction — real data only

Predicts **June–September monsoon rainfall** (all-India, % of normal) from ocean signals known by **the end of May**.

**Database:** NOAA (Niño 3.4, ONI, Indian Ocean Dipole, SOI) + IMD (monsoon rainfall), 1951–2026.
No value is typed in, estimated or calculated from rainfall. The same code powers the project website.""")

code("""!pip -q install xgboost shap scikit-learn
import io, urllib.request, warnings
import numpy as np, pandas as pd
from scipy.stats import norm, pearsonr
warnings.filterwarnings("ignore")
REPO = "%s"   # verified copies of the source files (same files the website uses)""" % REPO_RAW)

md("""## Cell 1 — Download the database

`SOURCE = "noaa"` downloads the ocean files **directly from NOAA** right now.
`SOURCE = "repo"` loads the verified copies saved in the project's GitHub repository (identical values, works offline from NOAA).""")

code('''SOURCE = "noaa"   # or "repo"

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")

def psl_table(url, name):
    """NOAA PSL monthly table -> Year, Jan..May (missing values -> NaN)."""
    rows = []
    for line in get(url).splitlines():
        p = line.split()
        if len(p) == 13 and p[0].isdigit() and 1951 <= int(p[0]) <= 2026:
            v = [float(x) for x in p[1:6]]
            rows.append([int(p[0])] + [x if x > -90 else np.nan for x in v])
    return pd.DataFrame(rows, columns=["Year"] + [f"{name}_{m}" for m in ["Jan", "Feb", "Mar", "Apr", "May"]])

if SOURCE == "noaa":
    nino = psl_table("https://psl.noaa.gov/data/correlation/nina34.anom.data", "Nino34")              # ERSST v6
    dmi  = psl_table("https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data", "DMI")      # HadISST 1.1
    soi  = psl_table("https://psl.noaa.gov/data/correlation/soi.data", "SOI")                         # NOAA CPC SOI
    oni_raw = pd.read_csv(io.StringIO(get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt")), sep=r"\\s+")
    oni = oni_raw[oni_raw.YR.between(1951, 2026)].pivot(index="YR", columns="SEAS", values="ANOM").reset_index()
    oni = oni.rename(columns={"YR": "Year"})[["Year", "MAM", "JAS"]].rename(columns={"MAM": "ONI_MAM", "JAS": "ONI_JAS"})
else:
    nino = pd.read_csv(f"{REPO}/raw/nino34_psl_ersstv6.csv").add_prefix("Nino34_").rename(columns={"Nino34_Year": "Year"})
    dmi  = pd.read_csv(f"{REPO}/raw/dmi_psl_hadisst.csv").add_prefix("DMI_").rename(columns={"DMI_Year": "Year"})
    soi  = pd.read_csv(f"{REPO}/raw/soi_cpc.csv").add_prefix("SOI_").rename(columns={"SOI_Year": "Year"})
    o1 = pd.read_csv(f"{REPO}/raw/oni_cpc.csv")[["Year", "MAM"]].rename(columns={"MAM": "ONI_MAM"})
    o2 = pd.read_csv(f"{REPO}/raw/oni_cpc_monsoon_season.csv")[["Year", "JAS"]].rename(columns={"JAS": "ONI_JAS"})
    oni = o1.merge(o2, on="Year")

# IMD all-India June-September rainfall, % departure from LPA (IMD table 1951-2025 + IMD 2026 season-end report)
# Source: https://mausam.imd.gov.in/responsive/ismr_departure.php  and IMD "Salient features of SW monsoon 2026" (87% of LPA)
rain = pd.read_csv(f"{REPO}/raw/imd_india_jjas_departure.csv")[["Year", "JJAS"]].rename(columns={"JJAS": "India_Dep_Pct"})

df = nino.merge(dmi, on="Year").merge(soi, on="Year").merge(oni, on="Year").merge(rain, on="Year")
print(df.shape, "| missing values in Feb-May inputs:", int(df.filter(regex="_(Feb|Mar|Apr|May)$").isna().sum().sum()))''')

md("""## Cell 2 — Build the 10 end-of-May inputs

For Niño 3.4, IOD (DMI) and SOI: the **May value**, the **Mar–May mean** and the **Feb→May trend**, plus the **Mar–May ONI**.
(The old April–June ONI is *not* used: it contains June, after the forecast date.)""")

code('''for p in ("Nino34", "DMI", "SOI"):
    df[f"{p}_MAM_Mean"] = df[[f"{p}_Mar", f"{p}_Apr", f"{p}_May"]].mean(axis=1)
    df[f"{p}_Feb_May_Tr"] = df[f"{p}_May"] - df[f"{p}_Feb"]

FEATURES = ["ONI_MAM", "Nino34_May", "Nino34_MAM_Mean", "Nino34_Feb_May_Tr",
            "DMI_May", "DMI_MAM_Mean", "DMI_Feb_May_Tr", "SOI_May", "SOI_MAM_Mean", "SOI_Feb_May_Tr"]
df["India_Rain_Pct"] = 100 + df["India_Dep_Pct"]
df["India_Deficient"] = (df["India_Rain_Pct"] < 90).astype(int)       # IMD: below 90% of LPA = deficient
df["El_Nino_Monsoon"] = df["ONI_JAS"] >= 0.5                          # label only, never an input

hist = df[df.Year <= 2025].reset_index(drop=True)                      # 2026 kept aside for the true test
print("Correlation of each input with rainfall (1951-2025):")
print(hist[FEATURES + ["India_Rain_Pct"]].corr()["India_Rain_Pct"].drop("India_Rain_Pct").round(2).sort_values())''')

md("## Cell 3 — Compare six models with leave-one-year-out testing (1951–2025)")

code('''from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBRegressor

SEED = 42
models = {
    "Climatology (always 100%)": (FEATURES, None),
    "ENSO-only linear": (["ONI_MAM", "Nino34_May"], make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
    "Multi-ocean linear (Ridge)": (FEATURES, make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
    "Random Forest": (FEATURES, RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features=0.5, random_state=SEED)),
    "XGBoost": (FEATURES, XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED, verbosity=0)),
    "Neural network (MLP)": (FEATURES, make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(8,), alpha=10.0, solver="lbfgs", max_iter=5000, random_state=SEED))),
}
y = hist["India_Rain_Pct"].values
n = len(y)
rows, preds = [], {}
for name, (cols, m) in models.items():
    X = hist[cols].values
    p = np.array([100.0 if m is None else m.fit(X[np.arange(n) != i], y[np.arange(n) != i]).predict(X[i:i+1])[0] for i in range(n)])
    preds[name] = p
    rmse = np.sqrt(np.mean((y - p) ** 2)); clim = np.sqrt(np.mean((y - 100) ** 2))
    rows.append({"Model": name, "RMSE": round(rmse, 2), "MAE": round(np.mean(np.abs(y - p)), 2),
                 "r": 0.0 if p.std() == 0 else round(pearsonr(y, p)[0], 2), "Skill vs climatology %": round(100 * (1 - rmse**2 / clim**2), 1)})
display(pd.DataFrame(rows))''')

md("## Cell 4 — Time-split test (train 1951–2010, test 2011–2025)")

code('''tr, te = hist[hist.Year < 2011], hist[hist.Year >= 2011]
out = []
for name, (cols, m) in models.items():
    p = np.full(len(te), 100.0) if m is None else m.fit(tr[cols].values, tr["India_Rain_Pct"].values).predict(te[cols].values)
    out.append({"Model": name, "Test RMSE": round(np.sqrt(np.mean((te["India_Rain_Pct"].values - p) ** 2)), 2),
                "r": 0.0 if np.std(p) == 0 else round(pearsonr(te["India_Rain_Pct"], p)[0], 2)})
display(pd.DataFrame(out))
print("Only 15 test years: much noisier than the 75-year test above.")''')

md("""## Cell 5 — The main algorithm and drought risk

`rain = b + Σ β·z` (Ridge regression on standardised inputs) and `risk = Φ((90 − rain) / s)`,
where `s` is the model's leave-one-year-out error. Risk levels: Low < 10%, Usual 10–20%, Elevated 20–35%, High ≥ 35%.""")

code('''def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))

def loo_rmse(X, y):
    e = [y[i] - ridge().fit(X[np.arange(len(y)) != i], y[np.arange(len(y)) != i]).predict(X[i:i+1])[0] for i in range(len(y))]
    return float(np.sqrt(np.mean(np.square(e))))

X = hist[FEATURES].values
risk = np.zeros(n)
for i in range(n):                                   # nested: error spread also learned without year i
    keep = np.arange(n) != i
    risk[i] = 100 * norm.cdf((90 - preds["Multi-ocean linear (Ridge)"][i]) / loo_rmse(X[keep], y[keep]))
hist["risk"] = risk
hist["level"] = pd.cut(risk, [0, 10, 20, 35, 100], labels=["Low", "Usual", "Elevated", "High"], right=False)
print("Drought rate by risk level (how often a deficient monsoon really happened):")
display(hist.groupby("level", observed=False)["India_Deficient"].agg(years="count", droughts="sum"))
print("ROC AUC:", round(roc_auc_score(hist.India_Deficient, risk), 2),
      "| Brier:", round(brier_score_loss(hist.India_Deficient, risk / 100), 3),
      "| base-rate Brier:", round(brier_score_loss(hist.India_Deficient, [(hist.India_Deficient.sum() - d) / (n - 1) for d in hist.India_Deficient]), 3))''')

md("## Cell 6 — The true test: forecast 2026 with a model trained only on 1951–2025")

code('''final = ridge().fit(X, y)
s = loo_rmse(X, y)
x26 = df.loc[df.Year == 2026, FEATURES].values
p26 = final.predict(x26)[0]
r26 = 100 * norm.cdf((90 - p26) / s)
z26 = (x26[0] - final[0].mean_) / final[0].scale_
push = pd.Series(final[-1].coef_ * z26, index=FEATURES).round(2)
print(f"2026 forecast: {p26:.1f}% of normal | drought risk {r26:.0f}% | actual (IMD): {df.loc[df.Year == 2026, 'India_Rain_Pct'].iloc[0]:.1f}%")
print(f"Intercept b = {final[-1].intercept_:.2f}, typical error s = {s:.2f}")
display(push.sort_values().to_frame("push (% pts)"))''')

md("## Cell 7 — Explainable AI (SHAP): 1997 vs 2026, each with its own year left out")

code('''import shap, matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, yr in zip(axes, [1997, 2026]):
    tr = df[(df.Year <= 2025) & (df.Year != yr)]
    m = ridge().fit(tr[FEATURES].values, tr["India_Rain_Pct"].values)
    Z = m[0].transform(tr[FEATURES].values)
    ex = shap.LinearExplainer(m[-1], Z)
    sv = ex.shap_values(m[0].transform(df.loc[df.Year == yr, FEATURES].values))[0]
    order = np.argsort(np.abs(sv))
    ax.barh(np.array(FEATURES)[order], sv[order], color=["#257de0" if v > 0 else "#c93a3b" for v in sv[order]])
    ax.axvline(0, color="#191919", lw=0.8)
    act = df.loc[df.Year == yr, "India_Rain_Pct"].iloc[0]
    ax.set_title(f"{yr}: forecast {m.predict(df.loc[df.Year == yr, FEATURES].values)[0]:.1f}% · actual {act:.1f}%")
    ax.set_xlabel("SHAP push on rainfall (% points)")
plt.tight_layout(); plt.show()''')

md("""## Cell 8 — South Interior Karnataka (harder test)

IMD sub-division rainfall: 1951–2017 from data.gov.in (as % of that series' 1971–2017 average), 2018–2026 from IMD's yearly reports (as % of IMD's 678.4 mm normal).""")

code('''old = pd.read_csv(f"{REPO}/raw/imd_sik_1951_2017.csv")[["Year", "SIK_Rain_mm"]]
old["SIK_Rain_Pct"] = 100 * old.SIK_Rain_mm / old.loc[old.Year.between(1971, 2017), "SIK_Rain_mm"].mean()
new = pd.read_csv(f"{REPO}/raw/imd_sik_recent.csv")[["Year", "SIK_Rain_mm"]]
new["SIK_Rain_Pct"] = 100 * new.SIK_Rain_mm / 678.4
sik = df.merge(pd.concat([old, new]), on="Year")
h = sik[sik.Year <= 2025].reset_index(drop=True)
Xs, ys = h[FEATURES].values, h["SIK_Rain_Pct"].values
p = np.array([ridge().fit(Xs[np.arange(len(ys)) != i], ys[np.arange(len(ys)) != i]).predict(Xs[i:i+1])[0] for i in range(len(ys))])
print("Ridge RMSE:", round(np.sqrt(np.mean((ys - p) ** 2)), 2), "| 'always normal' RMSE:", round(np.sqrt(np.mean((ys - 100) ** 2)), 2))
p26 = ridge().fit(Xs, ys).predict(sik.loc[sik.Year == 2026, FEATURES].values)[0]
print(f"2026: forecast {p26:.1f}% vs actual {sik.loc[sik.Year == 2026, 'SIK_Rain_Pct'].iloc[0]:.1f}%  -> no skill for this region")''')

md("## Cell 9 — Save the dataset")

code('''df.to_csv("monsoon_dataset_1951_2026.csv", index=False)
print("Saved monsoon_dataset_1951_2026.csv with", len(df), "rows")''')

nb["cells"] = C
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
import os
os.makedirs("notebook", exist_ok=True)
nbf.write(nb, "notebook/monsoon_prediction_real_data.ipynb")
print("written")
