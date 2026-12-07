"""Models, validation and explanations for India's monsoon rainfall prediction.

Shared by build_results.py (pre-computes the validation tables) and app.py (live predictions),
so the website and the notebook use exactly the same algorithm.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

FEATURES = [
    "ONI_MAM", "Nino34_May", "Nino34_MAM_Mean", "Nino34_Feb_May_Tr",
    "DMI_May", "DMI_MAM_Mean", "DMI_Feb_May_Tr",
    "SOI_May", "SOI_MAM_Mean", "SOI_Feb_May_Tr",
]
ENSO_ONLY = ["ONI_MAM", "Nino34_May"]
DEFICIT_LINE = 90.0  # IMD: below 90% of LPA = deficient monsoon
SEED = 42

FEATURE_INFO = {
    "ONI_MAM": ("Oceanic Niño Index, Mar–May", "°C", "3-month mean Niño 3.4 sea-surface temperature anomaly (NOAA CPC)"),
    "Nino34_May": ("Niño 3.4, May", "°C", "Pacific sea-surface temperature anomaly in May"),
    "Nino34_MAM_Mean": ("Niño 3.4, spring mean", "°C", "Average of March, April and May Niño 3.4"),
    "Nino34_Feb_May_Tr": ("Niño 3.4 trend, Feb→May", "°C", "May minus February: positive = Pacific warming up"),
    "DMI_May": ("IOD (DMI), May", "°C", "Indian Ocean Dipole Mode Index in May"),
    "DMI_MAM_Mean": ("IOD, spring mean", "°C", "Average of March, April and May DMI"),
    "DMI_Feb_May_Tr": ("IOD trend, Feb→May", "°C", "May minus February DMI"),
    "SOI_May": ("SOI, May", "index", "Southern Oscillation Index (Tahiti minus Darwin pressure) in May"),
    "SOI_MAM_Mean": ("SOI, spring mean", "index", "Average of March, April and May SOI"),
    "SOI_Feb_May_Tr": ("SOI trend, Feb→May", "index", "May minus February SOI: negative = El Niño-like change"),
}
GROUPS = {
    "Pacific (Niño 3.4 / ONI)": ["ONI_MAM", "Nino34_May", "Nino34_MAM_Mean"],
    "Indian Ocean (IOD)": ["DMI_May", "DMI_MAM_Mean"],
    "Air pressure (SOI)": ["SOI_May", "SOI_MAM_Mean"],
    "Feb→May trends": ["Nino34_Feb_May_Tr", "DMI_Feb_May_Tr", "SOI_Feb_May_Tr"],
}


def make_regressors():
    """The six rainfall models compared on the website. Name -> (features, model or None)."""
    return {
        "Climatology (always 100%)": (FEATURES, None),
        "ENSO-only linear": (ENSO_ONLY, make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "Multi-ocean linear (Ridge)": (FEATURES, make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        "Random Forest": (FEATURES, RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=5, max_features=0.5, random_state=SEED)),
        "XGBoost": (FEATURES, XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED, verbosity=0)),
        "Neural network (MLP)": (FEATURES, make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(8,), alpha=10.0, solver="lbfgs", max_iter=5000, random_state=SEED))),
    }


MAIN_MODEL = "Multi-ocean linear (Ridge)"
RIDGE_ALPHA = 10.0
RISK_LEVELS = [(10, "Low"), (20, "Usual"), (35, "Elevated"), (101, "High")]


def risk_level(risk_pct):
    for upper, name in RISK_LEVELS:
        if risk_pct < upper:
            return name
    return "High"


def _ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


def loocv_rmse_ridge(X, y):
    """Typical error of the Ridge model on years it has not seen (leave-one-year-out)."""
    err = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        err.append(y[i] - _ridge().fit(X[tr], y[tr]).predict(X[i:i + 1])[0])
    return float(np.sqrt(np.mean(np.square(err))))


class MainModel:
    """The project's forecasting algorithm.

    rainfall % = average year + sum of (weight x standardised ocean signal)
    drought risk = chance the real value lands below 90%, using the model's typical error.
    """

    def __init__(self, df, target="India_Rain_Pct", line=DEFICIT_LINE):
        self.target, self.line = target, line
        X, y = df[FEATURES].values, df[target].values
        self.pipe = _ridge().fit(X, y)
        sc, rg = self.pipe[0], self.pipe[-1]
        self.mean, self.std = sc.mean_, sc.scale_
        self.coef, self.intercept = rg.coef_, float(rg.intercept_)
        self.sigma = loocv_rmse_ridge(X, y)
        self.years = (int(df["Year"].min()), int(df["Year"].max()))
        self.n = len(df)

    def explain(self, x):
        """Every step of the calculation for one set of inputs (dict or row)."""
        x = np.array([float(x[f]) for f in FEATURES])
        z = (x - self.mean) / self.std
        contrib = self.coef * z
        pred = self.intercept + contrib.sum()
        risk = 100 * float(norm.cdf((self.line - pred) / self.sigma))
        return {"x": x, "z": z, "contrib": contrib, "pred": float(pred), "risk": risk, "level": risk_level(risk)}

    def to_dict(self):
        return {
            "features": FEATURES, "mean": self.mean.round(4).tolist(), "std": self.std.round(4).tolist(),
            "coef": self.coef.round(4).tolist(), "intercept": round(self.intercept, 4), "sigma": round(self.sigma, 4),
            "line": self.line, "years": self.years, "n": self.n, "alpha": RIDGE_ALPHA,
        }


def loo_params(df, target="India_Rain_Pct", line=DEFICIT_LINE):
    """Weights of the main model learned WITHOUT each year (for fair year-by-year demos)."""
    out = {}
    for yr in df["Year"]:
        d = MainModel(df[df["Year"] != yr], target, line).to_dict()
        out[int(yr)] = {k: d[k] for k in ("mean", "std", "coef", "intercept", "sigma")}
    return out


def nested_main_loocv(df, target="India_Rain_Pct", line=DEFICIT_LINE):
    """Leave-one-year-out for the main model, with the error spread also learned without the held-out year."""
    X, y = df[FEATURES].values, df[target].values
    pred, risk = np.zeros(len(y)), np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        pred[i] = _ridge().fit(X[tr], y[tr]).predict(X[i:i + 1])[0]
        sig = loocv_rmse_ridge(X[tr], y[tr])
        risk[i] = 100 * norm.cdf((line - pred[i]) / sig)
    return pred, risk


def make_classifiers():
    """Deficit-risk models: probability that rainfall falls below 90% of normal."""
    return {
        "Climatology (base rate)": None,
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000)),
        "Random Forest classifier": RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=SEED),
    }


def loocv_regression(df, target="India_Rain_Pct"):
    """Leave-one-year-out: for each year, train on all other years, predict the held-out year."""
    y = df[target].values
    out = {}
    for name, (cols, model) in make_regressors().items():
        X = df[cols].values
        pred = np.zeros(len(df))
        for i in range(len(df)):
            tr = np.arange(len(df)) != i
            if model is None:
                pred[i] = 100.0
            else:
                pred[i] = model.fit(X[tr], y[tr]).predict(X[i:i + 1])[0]
        out[name] = pred
    return out


def loocv_classification(df, target="India_Deficient"):
    y = df[target].values.astype(int)
    X = df[FEATURES].values
    out = {}
    for name, model in make_classifiers().items():
        prob = np.zeros(len(df))
        for i in range(len(df)):
            tr = np.arange(len(df)) != i
            prob[i] = y[tr].mean() if model is None else model.fit(X[tr], y[tr]).predict_proba(X[i:i + 1])[0, 1]
        out[name] = prob
    return out


def regression_scores(y, pred, line=DEFICIT_LINE):
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    clim_rmse = float(np.sqrt(mean_squared_error(y, np.full_like(y, 100.0))))
    r = 0.0 if np.std(pred) == 0 else float(pearsonr(y, pred)[0])
    defic = y < line
    return {
        "RMSE (% pts)": round(rmse, 2),
        "MAE (% pts)": round(float(mean_absolute_error(y, pred)), 2),
        "Correlation r": round(r, 2),
        "Skill vs climatology (%)": round(100 * (1 - rmse ** 2 / clim_rmse ** 2), 1),
        "Right direction (%)": None if np.std(pred) == 0 else round(100 * float(np.mean(np.sign(pred - 100) == np.sign(y - 100))), 1),
        "Droughts caught": f"{int(np.sum((pred < line) & defic))} of {int(defic.sum())}",
    }


def classification_scores(y, prob, threshold=0.5):
    hit = (prob >= threshold)
    tp = int(np.sum(hit & (y == 1)))
    fp = int(np.sum(hit & (y == 0)))
    return {
        "Droughts caught (hit rate)": f"{tp} of {int(y.sum())} ({100 * tp / max(1, y.sum()):.0f}%)",
        "False alarms": f"{fp} of {int((hit).sum())} warnings" if hit.sum() else "0 warnings",
        "Accuracy (%)": round(100 * float(np.mean(hit == y)), 1),
        # a base-rate forecast has no ranking skill: AUC 0.5 by definition
        "ROC AUC": round(float(roc_auc_score(y, prob)), 2) if np.ptp(prob) > 0.05 else 0.5,
        "Brier score (lower = better)": round(float(brier_score_loss(y, prob)), 3),
    }


def fit_final(df, reg_name="Random Forest", clf_name="Random Forest classifier"):
    """Train the final models on every year in df (the website trains on 1951-2025)."""
    cols, reg = make_regressors()[reg_name]
    reg.fit(df[cols].values, df["India_Rain_Pct"].values)
    clf = make_classifiers()[clf_name]
    clf.fit(df[FEATURES].values, df["India_Deficient"].values)
    return reg, clf


def gaussian_deficit_prob(pred, rmse):
    """Chance that the real rainfall ends below 90%, if errors are spread like past errors."""
    return float(norm.cdf((DEFICIT_LINE - pred) / rmse))
