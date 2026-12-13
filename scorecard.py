"""
Credit scorecard toolkit: cleaning, WoE binning, Information Value, logistic scorecard scaling.
Used by both the notebook and the Streamlit app.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

TARGET = "default"
SEED = 42

RENAME = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

LABELS = {
    "utilization": "Revolving credit utilisation",
    "age": "Age",
    "late_30_59": "Times 30–59 days late",
    "late_60_89": "Times 60–89 days late",
    "late_90": "Times 90+ days late",
    "debt_ratio": "Debt ratio",
    "monthly_income": "Monthly income",
    "open_credit_lines": "Open credit lines & loans",
    "real_estate_loans": "Real-estate loans",
    "dependents": "Dependents",
}

# Binning settings per variable: fixed edges for count variables, quantile search for continuous ones.
# monotonic=False allows a U-shape (e.g. both very few and very many credit lines are risky).
BIN_SPEC = {
    "utilization":       dict(max_bins=7),
    "age":               dict(max_bins=7),
    "late_30_59":        dict(edges=[0, 1, 2]),
    "late_60_89":        dict(edges=[0, 1]),
    "late_90":           dict(edges=[0, 1]),
    "debt_ratio":        dict(max_bins=6, monotonic=False),
    "monthly_income":    dict(max_bins=6),
    "open_credit_lines": dict(edges=[2, 5, 13, 20], monotonic=False),
    "real_estate_loans": dict(edges=[0, 2, 3], monotonic=False),
    "dependents":        dict(edges=[0, 1, 2]),
}


# ---------------------------------------------------------------- cleaning
def load_and_clean(path="data/cs-training.csv"):
    df = pd.read_csv(path, index_col=0).rename(columns=RENAME)
    # 96 / 98 in the past-due counts are special codes, not real counts → treat as missing
    for c in ["late_30_59", "late_60_89", "late_90"]:
        df.loc[df[c] >= 96, c] = np.nan
    df.loc[df["age"] < 18, "age"] = np.nan
    return df


# ---------------------------------------------------------------- binning
def _assign(x, edges):
    """Bin index for each value: right-closed bins on `edges`; NaN → -1 ('Missing')."""
    idx = np.searchsorted(np.asarray(edges, dtype=float), x.values, side="left")
    return pd.Series(np.where(x.isna(), -1, idx), index=x.index)


def _is_monotonic(rates):
    d = np.diff(rates)
    return np.all(d >= 0) or np.all(d <= 0)


def find_edges(x, y, max_bins=6, min_frac=0.05, monotonic=True, edges=None):
    """Quantile binning: start with max_bins and reduce until every bin has ≥ min_frac
    of the data and (optionally) the default rate is monotonic across bins."""
    if edges is not None:
        return list(edges)
    xs = x.dropna()
    for n in range(max_bins, 1, -1):
        cuts = np.unique(np.quantile(xs, np.linspace(0, 1, n + 1)[1:-1]))
        b = _assign(xs, cuts)
        counts = b.value_counts()
        if counts.min() / len(x) < min_frac or len(counts) < 2:
            continue
        rates = y.loc[xs.index].groupby(b).mean().sort_index().values
        if not monotonic or _is_monotonic(rates):
            return list(cuts)
    return [float(xs.median())]


def bin_labels(edges, decimals=2, integer=False):
    if integer:  # count-style labels: 0, 1, 2–4, 5+
        e = [int(v) for v in edges]
        rng = lambda a, b: f"{a}" if a == b else f"{a}–{b}"
        labs = [rng(0, e[0]) if e[0] > 0 else "0"]
        labs += [rng(a + 1, b) for a, b in zip(e[:-1], e[1:])]
        labs += [f"{e[-1] + 1}+"]
        return dict(enumerate(labs)) | {-1: "Missing"}
    fmt = lambda v: f"{v:,.{decimals}f}".rstrip("0").rstrip(".")
    labs = [f"≤ {fmt(edges[0])}"]
    labs += [f"{fmt(a)} – {fmt(b)}" for a, b in zip(edges[:-1], edges[1:])]
    labs += [f"> {fmt(edges[-1])}"]
    return dict(enumerate(labs)) | {-1: "Missing"}


def woe_table(x, y, edges):
    """WoE = ln(%good / %bad); positive WoE = safer than average."""
    b = _assign(x, edges)
    t = pd.DataFrame({"bin": b, "y": y}).groupby("bin")["y"].agg(count="size", bad="sum")
    t["good"] = t["count"] - t["bad"]
    g, bd = t["good"].sum(), t["bad"].sum()
    t["pct_good"] = (t["good"] + 0.5) / g          # +0.5 smoothing avoids log(0)
    t["pct_bad"] = (t["bad"] + 0.5) / bd
    t["bad_rate"] = t["bad"] / t["count"]
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    xs = x.dropna()
    integer = bool(np.all(np.mod(xs, 1) == 0) and np.all(np.mod(edges, 1) == 0))
    t["range"] = t.index.map(bin_labels(edges, integer=integer))
    t["share"] = t["count"] / t["count"].sum()
    return t[["range", "count", "share", "bad", "bad_rate", "woe", "iv"]]


class WoEBinner:
    def __init__(self, spec=BIN_SPEC):
        self.spec = spec

    def fit(self, X, y):
        self.edges_, self.tables_ = {}, {}
        for col, kw in self.spec.items():
            self.edges_[col] = find_edges(X[col], y, **kw)
            self.tables_[col] = woe_table(X[col], y, self.edges_[col])
        return self

    @property
    def iv_(self):
        return pd.Series({c: t["iv"].sum() for c, t in self.tables_.items()}).sort_values(ascending=False)

    def transform(self, X, cols=None):
        out = {}
        for col in cols or self.spec:
            b = _assign(X[col], self.edges_[col])
            woe = self.tables_[col]["woe"]
            # bins unseen in training (e.g. Missing) get WoE 0 = neutral
            out[col] = b.map(woe).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def bins(self, X, cols=None):
        return pd.DataFrame({c: _assign(X[c], self.edges_[c]) for c in (cols or self.spec)}, index=X.index)


# ---------------------------------------------------------------- scorecard
class Scorecard:
    """Logistic regression on WoE features, scaled to points.
    Score = offset + factor · ln(odds of being good); PDO = points to double the odds."""

    def __init__(self, base_score=600, base_odds=50, pdo=20):
        self.base_score, self.base_odds, self.pdo = base_score, base_odds, pdo
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, binner, X, y, features):
        self.binner, self.features = binner, list(features)
        W = binner.transform(X, self.features)
        self.model = LogisticRegression(C=1e6, max_iter=1000).fit(W, y)
        b0, betas = self.model.intercept_[0], self.model.coef_[0]
        n = len(self.features)
        rows = []
        for col, beta in zip(self.features, betas):
            t = binner.tables_[col]
            for bin_id, r in t.iterrows():
                pts = (self.offset - self.factor * b0) / n - self.factor * beta * r["woe"]
                rows.append({"feature": col, "bin": bin_id, "range": r["range"], "woe": r["woe"],
                             "bad_rate": r["bad_rate"], "share": r["share"], "points": int(round(pts))})
        self.table = pd.DataFrame(rows)
        # points for bins unseen in training (WoE 0)
        self.neutral = {c: int(round((self.offset - self.factor * b0) / n)) for c in self.features}
        return self

    def points(self, X):
        B = self.binner.bins(X, self.features)
        out = {}
        for col in self.features:
            m = self.table[self.table.feature == col].set_index("bin")["points"]
            out[col] = B[col].map(m).fillna(self.neutral[col]).astype(int)
        return pd.DataFrame(out, index=X.index)

    def score(self, X):
        return self.points(X).sum(axis=1)

    def predict_proba(self, X):
        return self.model.predict_proba(self.binner.transform(X, self.features))[:, 1]

    def score_to_pd(self, score):
        """Probability of default implied by a score."""
        odds_good = np.exp((np.asarray(score) - self.offset) / self.factor)
        return 1 / (1 + odds_good)


# ---------------------------------------------------------------- metrics
def ks_stat(y, score):
    """Max separation between cumulative score distributions of goods and bads."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort_values("s")
    cb = d["y"].cumsum() / d["y"].sum()
    cg = (1 - d["y"]).cumsum() / (1 - d["y"]).sum()
    return float(np.max(np.abs(cb - cg)))


def psi(expected, actual, bins=10):
    """Population Stability Index between two score distributions."""
    cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(cuts, expected), minlength=len(cuts) + 1) / len(expected)
    a = np.bincount(np.searchsorted(cuts, actual), minlength=len(cuts) + 1) / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
