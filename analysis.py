"""
COM6103 Assessment 1 - ICO Data Security Incident Trends analysis.

Questions
  Q1  Are cyber incidents a growing share of personal data breaches reported to the ICO (2019-2026)?
  Q2  Do cyber incidents affect more people than non-cyber incidents?
  Q3  What predicts whether the ICO opens an investigation - and does reporting after
      the 72-hour UK GDPR deadline (Art. 33) make it more likely?

Run:  python analysis.py
Input: data/ico_raw.csv.gz  (ICO download, gzip-compressed, otherwise unmodified;, Q1 2019 - Q3 2026)
Output: outputs/results.json, outputs/cleaning_log.md, dashboard/data.js
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.dummy import DummyClassifier

RAW = Path("data/ico_raw.csv.gz")  # gzip-compressed to fit GitHub upload limit; pandas reads it directly
OUT = Path("outputs")
DASH = Path("dashboard")
OUT.mkdir(exist_ok=True)
DASH.mkdir(exist_ok=True)

log = []  # cleaning log: every change to the data is recorded here


def note(msg):
    log.append(msg)
    print("-", msg)


# ---------------------------------------------------------------- 1. LOAD
raw = pd.read_csv(RAW)
note(f"Loaded {len(raw):,} rows x {raw.shape[1]} columns from {RAW.name}.")
note(f"Blank (NaN) cells: {int(raw.isna().sum().sum())}. Missing values are coded as text "
     "('Unknown', 'Not Provided', 'Unassigned', 'Not Yet Assigned').")

# ---------------------------------------------------------------- 2. RESHAPE
# The file is in 'long' format: one row per incident x data-subject type x data type.
INCIDENT_COLS = ["Year", "Quarter", "Decision Taken", "Incident Category", "Incident Type",
                 "No. Data Subjects Affected", "Sector", "Time Taken to Report"]
varying = int((raw.groupby("BI Reference")[INCIDENT_COLS].nunique() > 1).sum().sum())
note(f"Checked incident-level fields are identical within each BI Reference: {varying} conflicts found.")

inc = raw.drop_duplicates("BI Reference")[["BI Reference"] + INCIDENT_COLS].copy()
note(f"De-duplicated to one row per incident: {len(raw):,} rows -> {len(inc):,} incidents "
     f"(counting raw rows would inflate totals by x{len(raw) / len(inc):.2f}).")

# Multi-valued fields kept as incident-level flags (for the equality / diversity analysis)
subj = raw.groupby("BI Reference")["Data Subject Type"].apply(set)
dtyp = raw.groupby("BI Reference")["Data Type"].apply(set)
inc["subjects"] = inc["BI Reference"].map(subj)
inc["datatypes"] = inc["BI Reference"].map(dtyp)

# ---------------------------------------------------------------- 3. DERIVED FIELDS
inc["q"] = inc["Quarter"].str.extract(r"(\d)").astype(int)
inc["t"] = (inc["Year"] - 2019) * 4 + (inc["q"] - 1)          # quarters since Q1 2019
inc["period"] = inc["Year"].astype(str) + " Q" + inc["q"].astype(str)
inc["cyber"] = (inc["Incident Category"] == "Cyber").astype(int)
note("Created t (quarter index, 0 = 2019 Q1), period label, and binary cyber flag.")

SIZE_ORDER = ["1 to 9", "10 to 99", "100 to 1k", "1k to 10k", "10k to 100k", "100k and above"]
inc["size_rank"] = inc["No. Data Subjects Affected"].map({s: i for i, s in enumerate(SIZE_ORDER)})
note("Mapped 'No. Data Subjects Affected' ranges to an ordinal 0-5 scale; 'Unknown' left missing "
     f"({int(inc['size_rank'].isna().sum()):,} incidents).")

inc["late"] = inc["Time Taken to Report"].isin(["72 hours to 1 week", "More than 1 week"]).astype(int)
note("Created 'late' flag = reported after 72 hours (UK GDPR Art. 33 deadline). Note: field measures "
     "time from discovery to report as recorded by ICO; it is banded so exact hours are unknown.")

SENSITIVE = ["Health data", "Data revealing racial or ethnic origin", "Religious or philosophical beliefs",
             "Sexual orientation data", "Sex life data", "Genetic or biometric data", "Trade union membership",
             "Gender Reassignment Data", "Political opinions"]
inc["special_cat"] = inc["datatypes"].apply(lambda s: int(bool(s & set(SENSITIVE))))
inc["children"] = inc["subjects"].apply(lambda s: int("Children" in s))
inc["vulnerable"] = inc["subjects"].apply(lambda s: int("Vulnerable adults" in s))
note("Created incident flags: special_cat (any UK GDPR Art. 9 special-category data type), children, vulnerable.")

# ---------------------------------------------------------------- 4. DESCRIPTIVES
R = {"n_rows_raw": len(raw), "n_incidents": len(inc)}
R["cyber_n"] = int(inc.cyber.sum())
R["cyber_share_overall"] = float(inc.cyber.mean())

qtr = (inc.groupby(["t", "period"])
          .agg(total=("cyber", "size"), cyber=("cyber", "sum"))
          .reset_index().sort_values("t"))
qtr["share"] = qtr.cyber / qtr.total
qtr["noncyber"] = qtr.total - qtr.cyber

yr = inc.groupby("Year").agg(total=("cyber", "size"), cyber=("cyber", "sum")).reset_index()
yr["share"] = yr.cyber / yr.total
R["share_by_year"] = {int(r.Year): round(float(r.share), 4) for r in yr.itertuples()}

types = (inc.groupby(["Incident Category", "Incident Type"]).size()
            .reset_index(name="n").sort_values("n", ascending=False))

sector = (inc.groupby("Sector").agg(total=("cyber", "size"), cyber=("cyber", "sum"))
             .reset_index().sort_values("total", ascending=False))
sector["share"] = sector.cyber / sector.total

# ---------------------------------------------------------------- 5. Q1  TREND IN CYBER SHARE
def logit_irls(X, y, names, max_iter=50):
    """Unpenalised logistic regression by IRLS; returns coefficients, SEs, p-values, ORs + 95% CI.
    (statsmodels was not available, so implemented directly and checked against sklearn below.)"""
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    z = b / se
    pval = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame({"term": names, "coef": b, "se": se, "z": z, "p": pval,
                         "OR": np.exp(b), "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se)})


def q1_model(d):
    X = np.column_stack([np.ones(len(d)), d.t / 4])  # slope per YEAR
    return logit_irls(X, d.cyber, ["const", "per_year"]).set_index("term").loc["per_year"]

m_all = q1_model(inc)
m_ex2023q2 = q1_model(inc[inc.period != "2023 Q2"])
m_pre2026 = q1_model(inc[inc.Year < 2026])
m_post2022 = q1_model(inc[inc.Year >= 2022])

# Cochran-Armitage-style check: chi-square of cyber vs year
ct_year = pd.crosstab(inc.Year, inc.cyber)
chi_y = stats.chi2_contingency(ct_year)
# Quarterly share regression (descriptive, shown on chart)
lr = stats.linregress(qtr.t / 4, qtr.share)

R["Q1"] = {
    "OR_per_year": float(m_all.OR), "CI": [float(m_all.OR_lo), float(m_all.OR_hi)], "p": float(m_all.p),
    "sensitivity": {
        "excluding_2023Q2_spike": {"OR": float(m_ex2023q2.OR), "p": float(m_ex2023q2.p)},
        "excluding_2026": {"OR": float(m_pre2026.OR), "p": float(m_pre2026.p)},
        "2022_onwards_only": {"OR": float(m_post2022.OR), "p": float(m_post2022.p)},
    },
    "chi2_year": {"chi2": float(chi_y[0]), "dof": int(chi_y[2]), "p": float(chi_y[1])},
    "linear_share_slope_pp_per_year": float(lr.slope * 100), "linear_r2": float(lr.rvalue ** 2),
    "share_first_q": float(qtr.share.iloc[0]), "share_last_q": float(qtr.share.iloc[-1]),
    "peak_q": qtr.loc[qtr.share.idxmax(), "period"], "peak_share": float(qtr.share.max()),
}

# ---------------------------------------------------------------- 6. Q2  SCALE: CYBER vs NON-CYBER
known = inc.dropna(subset=["size_rank"])
note(f"Q2 uses incidents with a known size: {len(known):,} ({len(inc) - len(known):,} 'Unknown' excluded).")
a = known.loc[known.cyber == 1, "size_rank"]; b_ = known.loc[known.cyber == 0, "size_rank"]
mw = stats.mannwhitneyu(a, b_, alternative="two-sided")
rank_biserial = 2 * mw.statistic / (len(a) * len(b_)) - 1        # >0 means cyber larger
ct_size = pd.crosstab(known.cyber, known.size_rank)
chi_s = stats.chi2_contingency(ct_size)
cramers_v = np.sqrt(chi_s[0] / (ct_size.values.sum() * (min(ct_size.shape) - 1)))
big = known.size_rank >= 3   # 1,000+ people
R["Q2"] = {
    "n_known": len(known), "n_unknown": int(len(inc) - len(known)),
    "median_cyber": SIZE_ORDER[int(a.median())], "median_noncyber": SIZE_ORDER[int(b_.median())],
    "mannwhitney_U": float(mw.statistic), "p": float(mw.pvalue), "rank_biserial": float(rank_biserial),
    "chi2": float(chi_s[0]), "dof": int(chi_s[2]), "cramers_v": float(cramers_v),
    "pct_1k_plus_cyber": float(big[known.cyber == 1].mean()), "pct_1k_plus_noncyber": float(big[known.cyber == 0].mean()),
    "pct_100k_plus_cyber": float((known.size_rank == 5)[known.cyber == 1].mean()),
    "pct_100k_plus_noncyber": float((known.size_rank == 5)[known.cyber == 0].mean()),
    "unknown_rate_cyber": float(inc[inc.cyber == 1].size_rank.isna().mean()),
    "unknown_rate_noncyber": float(inc[inc.cyber == 0].size_rank.isna().mean()),
}
# Sensitivity: 'Unknown' sizes are not missing at random (far more common for cyber).
# Bound the result: worst case for our claim = every unknown cyber incident is smallest (0)
# and every unknown non-cyber incident is largest (5).
w = inc.copy()
w["sr"] = w.size_rank
w.loc[w.sr.isna() & (w.cyber == 1), "sr"] = 0
w.loc[w.sr.isna() & (w.cyber == 0), "sr"] = 5
wa, wb = w.loc[w.cyber == 1, "sr"], w.loc[w.cyber == 0, "sr"]
mw_w = stats.mannwhitneyu(wa, wb, alternative="two-sided")
R["Q2"]["worst_case_rank_biserial"] = float(2 * mw_w.statistic / (len(wa) * len(wb)) - 1)
R["Q2"]["worst_case_p"] = float(mw_w.pvalue)
note("Q2 sensitivity: re-ran test with 'Unknown' sizes imputed against the hypothesis (cyber=smallest, non-cyber=largest).")

size_dist = (known.groupby(["cyber", "size_rank"]).size()
                  .groupby(level=0).apply(lambda s: s / s.sum()).reset_index(level=0, drop=True))

# Size by cyber incident type (for dashboard drill-down)
type_size = (known[known.cyber == 1].groupby("Incident Type")
             .agg(n=("size_rank", "size"), pct_1k=("size_rank", lambda s: (s >= 3).mean()))
             .reset_index().sort_values("pct_1k", ascending=False))

# ---------------------------------------------------------------- 7. Q3  WHAT PREDICTS INVESTIGATION?
m = inc[inc["Decision Taken"] != "Not Yet Assigned"].copy()
note(f"Q3 excludes {int((inc['Decision Taken'] == 'Not Yet Assigned').sum()):,} incidents with decision "
     "'Not Yet Assigned' (outcome not yet known).")
m["investigated"] = m["Decision Taken"].isin(["Investigation Pursued", "Regulatory action taken"]).astype(int)
note("Q3 outcome: investigated = 'Investigation Pursued' or 'Regulatory action taken' (the latter only "
     f"{int((m['Decision Taken'] == 'Regulatory action taken').sum())} cases, so merged).")

TOP_SECTORS = sector.Sector.head(10).tolist()
m["sector_g"] = np.where(m.Sector.isin(TOP_SECTORS), m.Sector, "Other sectors")
m["size_g"] = m["No. Data Subjects Affected"]
m["report_g"] = m["Time Taken to Report"]
note("Q3 sectors outside the 10 largest grouped as 'Other sectors' to avoid unstable estimates for tiny groups.")

def dummies(col, ref):
    d = pd.get_dummies(m[col], prefix=col, dtype=float)
    return d.drop(columns=f"{col}_{ref}")

Xdf = pd.concat([
    m[["cyber", "special_cat", "children", "vulnerable"]].astype(float),
    dummies("report_g", "Less than 24 hours"),
    dummies("size_g", "1 to 9"),
    dummies("sector_g", "Other sectors"),
    pd.get_dummies(m.Year, prefix="year", dtype=float).drop(columns="year_2019"),
], axis=1)
X = np.column_stack([np.ones(len(Xdf)), Xdf.values])
names = ["const"] + list(Xdf.columns)
coef = logit_irls(X, m.investigated, names)

# Cross-validated performance vs baseline and a non-linear alternative
cv = StratifiedKFold(5, shuffle=True, random_state=42)
auc_lr = cross_val_score(LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=200), Xdf.values, m.investigated, cv=cv, scoring="roc_auc")
auc_gb = cross_val_score(HistGradientBoostingClassifier(random_state=42), Xdf.values, m.investigated, cv=cv, scoring="roc_auc")
auc_dummy = cross_val_score(DummyClassifier(strategy="prior"), Xdf.values, m.investigated, cv=cv, scoring="roc_auc")
# sanity check IRLS against sklearn
sk = LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=200).fit(Xdf.values, m.investigated)
max_diff = float(np.max(np.abs(sk.coef_[0] - coef.coef.values[1:])))

raw_rate = m.groupby("report_g").investigated.mean()
R["Q3"] = {
    "n": len(m), "base_rate": float(m.investigated.mean()),
    "raw_rate_by_report_time": {k: float(v) for k, v in raw_rate.items()},
    "raw_rate_cyber": float(m[m.cyber == 1].investigated.mean()),
    "raw_rate_noncyber": float(m[m.cyber == 0].investigated.mean()),
    "cv_auc_logistic": [float(auc_lr.mean()), float(auc_lr.std())],
    "cv_auc_gradient_boosting": [float(auc_gb.mean()), float(auc_gb.std())],
    "cv_auc_baseline": float(auc_dummy.mean()),
    "irls_vs_sklearn_max_coef_diff": max_diff,
    "late_share": float(m.late.mean()),
    "coefficients": coef.round(6).to_dict(orient="records"),
}

# ---------------------------------------------------------------- 8. EQUALITY / DIVERSITY DESCRIPTIVES
subj_counts = (raw.drop_duplicates(["BI Reference", "Data Subject Type"])["Data Subject Type"]
                  .value_counts().rename_axis("subject").reset_index(name="n"))
dtype_counts = (raw.drop_duplicates(["BI Reference", "Data Type"])["Data Type"]
                   .value_counts().rename_axis("dtype").reset_index(name="n"))
R["equality"] = {
    "pct_special_category": float(inc.special_cat.mean()),
    "pct_children": float(inc.children.mean()), "pct_vulnerable": float(inc.vulnerable.mean()),
    "cyber_share_children": float(inc[inc.children == 1].cyber.mean()),
    "pct_sector_unknown": float((inc.Sector.isin(["Unknown", "Unassigned"])).mean()),
    "pct_type_not_provided": float((inc["Incident Type"] == "Not Provided").mean()),
}

# ---------------------------------------------------------------- 9. SAVE
(OUT / "results.json").write_text(json.dumps(R, indent=2, default=str))
(OUT / "cleaning_log.md").write_text("# Cleaning and preparation log\n\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(log)) + "\n")
coef.to_csv(OUT / "q3_logistic_coefficients.csv", index=False)

# Compact incident table for dashboard filtering (codes keep file small)
cats = {c: sorted(inc[c].unique().tolist()) for c in ["Sector", "Incident Type", "No. Data Subjects Affected",
                                                       "Time Taken to Report", "Decision Taken"]}
rows = inc.assign(**{c: inc[c].map({v: i for i, v in enumerate(cats[c])}) for c in cats})
dash = {
    "cats": cats, "sizeOrder": SIZE_ORDER,
    "rows": rows[["t", "cyber", "Sector", "Incident Type", "No. Data Subjects Affected",
                  "Time Taken to Report", "Decision Taken", "special_cat", "children", "vulnerable"]].values.tolist(),
    "periods": qtr.period.tolist(),
    "q1fit": {"slope": float(lr.slope), "intercept": float(lr.intercept)},
    "sizeDist": {str(k): v for k, v in size_dist.unstack(fill_value=0).to_dict(orient="index").items()},
    "typeSize": type_size.to_dict(orient="records"),
    "coef": coef[coef.term != "const"].to_dict(orient="records"),
    "subjects": subj_counts.to_dict(orient="records"), "dtypes": dtype_counts.to_dict(orient="records"),
    "R": R,
}
(DASH / "data.js").write_text("const DATA = " + json.dumps(dash, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + ";")
print(json.dumps({k: v for k, v in R.items() if k != "Q3"}, indent=1, default=str))
print(json.dumps({k: v for k, v in R["Q3"].items() if k != "coefficients"}, indent=1))
print(coef.round(3).to_string())
