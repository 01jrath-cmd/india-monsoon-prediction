"""Pre-compute every validation number shown on the website -> results/results.json.

Run after build_data.py. Takes about 2 minutes (leave-one-year-out for six models).
"""
import json
import os
import warnings
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import model as M

warnings.filterwarnings("ignore")
TEST_FROM = 2011  # time-split test: train 1951-2010, test 2011-2025


def r1(a):
    return [None if pd.isna(v) else round(float(v), 1) for v in a]


def reliability(df_hist, risk, target_def):
    rows = []
    lo = 0
    for upper, name in M.RISK_LEVELS:
        m = (risk >= lo) & (risk < upper)
        n = int(m.sum())
        k = int(df_hist[target_def][m].sum())
        rows.append({"Risk level": name, "Range": f"{lo}–{min(upper, 100)}%", "Years": n,
                     "Droughts that happened": k, "Drought rate": f"{100 * k / n:.0f}%" if n else "–"})
        lo = upper
    return rows


def time_split(hist, target):
    tr, te = hist[hist.Year < TEST_FROM], hist[hist.Year >= TEST_FROM]
    out = {}
    for name, (cols, mdl) in M.make_regressors().items():
        pred = np.full(len(te), 100.0) if mdl is None else mdl.fit(tr[cols].values, tr[target].values).predict(te[cols].values)
        y = te[target].values
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        out[name] = {"RMSE (% pts)": round(rmse, 2), "Correlation r": round(float(pearsonr(y, pred)[0]), 2) if np.std(pred) > 0 else 0.0,
                     "pred": r1(pred)}
    out["_years"] = te.Year.tolist()
    out["_actual"] = r1(te[target].values)
    return out


def run_target(df, target, deficit_col, line):
    hist = df[(df.Year <= 2025) & df[target].notna()].reset_index(drop=True)
    y = hist[target].values
    res = {"years": hist.Year.tolist(), "actual": r1(y), "line": line}

    # 1. Leave-one-year-out for all six rainfall models
    preds = M.loocv_regression(hist, target)
    res["loocv_pred"] = {k: r1(v) for k, v in preds.items()}
    res["scores"] = {k: M.regression_scores(y, v, line) for k, v in preds.items()}

    # 2. Main model with nested error spread -> honest drought-risk numbers
    p_main, risk = M.nested_main_loocv(hist, target, line)
    res["main_pred"], res["main_risk"] = r1(p_main), r1(risk)
    res["reliability"] = reliability(hist, risk, deficit_col)

    # 3. Drought-warning models compared
    yc = hist[deficit_col].values.astype(int)
    cls = M.loocv_classification(hist, deficit_col)
    warn = {}
    for k, v in cls.items():
        s = M.classification_scores(yc, v)
        s["Warning rule"] = "never warns" if "Climatology" in k else "probability ≥ 50%"
        warn[k] = s
    s = M.classification_scores(yc, risk / 100, threshold=0.20)
    s["Warning rule"] = "risk ≥ 20% (Elevated or High)"
    warn["Main model risk (Ridge + error spread)"] = s
    res["warning_scores"] = warn
    res["base_rate"] = round(100 * float(yc.mean()), 1)

    # 4. Time split
    res["time_split"] = time_split(hist, target)

    # 5. Real forecast for 2026: trained only on 1951-2025
    final = M.MainModel(hist, target, line)
    res["final_model"] = final.to_dict()
    res["loo_params"] = M.loo_params(hist, target, line)
    res["loo_params"][2026] = {k: res["final_model"][k] for k in ("mean", "std", "coef", "intercept", "sigma")}
    row26 = df[df.Year == 2026].iloc[0]
    e = final.explain(row26)
    res["forecast_2026"] = {
        "pred": round(e["pred"], 1), "risk": round(e["risk"], 1), "level": e["level"],
        "actual": None if pd.isna(row26[target]) else round(float(row26[target]), 1),
        "contrib": dict(zip(M.FEATURES, [round(float(c), 2) for c in e["contrib"]])),
        "other_models": {},
    }
    for name, (cols, mdl) in M.make_regressors().items():
        res["forecast_2026"]["other_models"][name] = 100.0 if mdl is None else round(float(
            mdl.fit(hist[cols].values, y).predict(row26[cols].values.reshape(1, -1).astype(float))[0]), 1)
    return res


def main():
    df = pd.read_csv("data/monsoon_dataset_1951_2026.csv")
    out = {"built": date.today().isoformat(), "features": M.FEATURES, "feature_info": M.FEATURE_INFO,
           "groups": M.GROUPS, "risk_levels": M.RISK_LEVELS, "main_model": M.MAIN_MODEL}
    out["india"] = run_target(df, "India_Rain_Pct", "India_Deficient", M.DEFICIT_LINE)
    if "SIK_Rain_Pct" in df.columns:
        out["sik"] = run_target(df, "SIK_Rain_Pct", "SIK_Deficient", 80.0)
    os.makedirs("results", exist_ok=True)
    with open("results/results.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for key in ("india", "sik"):
        if key in out:
            print(key, pd.DataFrame(out[key]["scores"]).T.to_string())
            print(key, "2026:", {k: out[key]["forecast_2026"][k] for k in ("pred", "risk", "level", "actual")})
            print(pd.DataFrame(out[key]["warning_scores"]).T.to_string())
            print(pd.DataFrame(out[key]["reliability"]).to_string(index=False))


if __name__ == "__main__":
    main()
