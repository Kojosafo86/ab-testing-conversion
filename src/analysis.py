"""
End-to-end A/B test analysis: landing-page conversion experiment.
Run to verify every figure used in the notebook / report.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest,
    proportion_confint,
    confint_proportions_2indep,
    proportion_effectsize,
)
from statsmodels.stats.power import NormalIndPower

RNG = np.random.default_rng(42)
ALPHA = 0.05
pd.set_option("display.width", 120)

def line(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

# ---------------------------------------------------------------- load
line("1. LOAD & INSPECT")
df = pd.read_csv("data/ab_data.csv", parse_dates=["timestamp"])
print(f"rows: {len(df):,}   cols: {list(df.columns)}")
print(df.head(3).to_string(index=False))
print("\nmissing values:\n", df.isna().sum().to_string())
print("\ndate range:", df.timestamp.min(), "->", df.timestamp.max())
print("span (days):", (df.timestamp.max() - df.timestamp.min()).days)

# ---------------------------------------------------------------- DQ
line("2. DATA QUALITY")
# group <-> landing_page consistency
mismatch = df[((df.group == "treatment") != (df.landing_page == "new_page"))]
print(f"group/landing_page mismatches: {len(mismatch):,} "
      f"({len(mismatch)/len(df):.2%})")
print(pd.crosstab(df.group, df.landing_page).to_string())

clean = df[((df.group == "treatment") == (df.landing_page == "new_page"))].copy()
dupe_ids = clean[clean.user_id.duplicated(keep=False)].user_id.nunique()
print(f"\nduplicate user_ids after removing mismatches: {dupe_ids}")
clean = clean.drop_duplicates(subset="user_id", keep="first")
print(f"clean rows: {len(clean):,}  (dropped {len(df)-len(clean):,} total)")

# ---------------------------------------------------------------- SRM
line("3. SAMPLE RATIO MISMATCH (SRM) CHECK")
counts = clean.group.value_counts()
n_ctrl, n_trt = counts["control"], counts["treatment"]
chi2, p_srm = stats.chisquare([n_ctrl, n_trt],
                              [sum(counts)/2, sum(counts)/2])[:2]
print(f"control: {n_ctrl:,}   treatment: {n_trt:,}   "
      f"split: {n_ctrl/sum(counts):.4f} / {n_trt/sum(counts):.4f}")
print(f"chi-square gof vs 50/50: chi2={chi2:.3f}  p={p_srm:.3f}  "
      f"-> {'SRM DETECTED' if p_srm < 0.01 else 'no SRM, randomisation healthy'}")

# ---------------------------------------------------------------- baseline
line("4. BASELINE METRICS")
g = clean.groupby("group")["converted"].agg(["sum", "count", "mean"])
g.columns = ["conversions", "users", "rate"]
print(g.to_string())
p_ctrl = g.loc["control", "rate"]
p_trt = g.loc["treatment", "rate"]
conv_ctrl, conv_trt = int(g.loc["control","conversions"]), int(g.loc["treatment","conversions"])
abs_lift = p_trt - p_ctrl
rel_lift = abs_lift / p_ctrl
print(f"\ncontrol rate : {p_ctrl:.4%}")
print(f"treatment rate: {p_trt:.4%}")
print(f"absolute lift : {abs_lift:+.4%}")
print(f"relative lift : {rel_lift:+.2%}")

# ---------------------------------------------------------------- power/design
line("5. EXPERIMENT DESIGN / POWER")
# Forward design: if we'd wanted to detect a 1% RELATIVE lift on baseline
mde_rel = 0.02          # 2% relative improvement target
p2 = p_ctrl * (1 + mde_rel)
eff = proportion_effectsize(p2, p_ctrl)
analysis = NormalIndPower()
n_needed = analysis.solve_power(effect_size=eff, alpha=ALPHA, power=0.8,
                                alternative="two-sided", ratio=1)
print(f"To detect a {mde_rel:.0%} relative lift "
      f"({p_ctrl:.4f} -> {p2:.4f}) at 80% power, alpha=0.05:")
print(f"  required n PER GROUP: {n_needed:,.0f}   (we have ~{n_ctrl:,})")
# Retrospective: power actually achieved for the OBSERVED effect
eff_obs = proportion_effectsize(p_trt, p_ctrl)
power_obs = analysis.power(effect_size=abs(eff_obs), nobs1=n_trt, alpha=ALPHA,
                           alternative="two-sided", ratio=n_ctrl/n_trt)
print(f"  achieved power for the observed effect: {power_obs:.2%}")

# ---------------------------------------------------------------- test
line("6. HYPOTHESIS TEST  (two-proportion z-test)")
z, p_val = proportions_ztest([conv_trt, conv_ctrl], [n_trt, n_ctrl],
                             alternative="larger")  # H1: new > old
print(f"H0: p_new <= p_old   H1: p_new > p_old  (one-sided)")
print(f"z = {z:.4f}   p = {p_val:.4f}")
z2, p_val2 = proportions_ztest([conv_trt, conv_ctrl], [n_trt, n_ctrl])
print(f"two-sided p = {p_val2:.4f}")
ci_low, ci_high = confint_proportions_2indep(conv_trt, n_trt, conv_ctrl, n_ctrl,
                                             compare="diff", method="newcomb")
print(f"95% CI for (p_new - p_old): [{ci_low:+.4%}, {ci_high:+.4%}]")
cohens_h = eff_obs
print(f"Cohen's h (effect size): {cohens_h:+.4f}  (|h|<0.2 = negligible)")
print(f"DECISION: {'reject H0' if p_val < ALPHA else 'FAIL TO REJECT H0'} "
      f"-> {'ship' if p_val < ALPHA else 'do NOT ship the new page'}")

# ---------------------------------------------------------------- bootstrap
line("7. BOOTSTRAP CI (robustness check, 10k resamples)")
trt_vals = clean.loc[clean.group=="treatment","converted"].to_numpy()
ctrl_vals = clean.loc[clean.group=="control","converted"].to_numpy()
boot = np.empty(10000)
for i in range(10000):
    boot[i] = (RNG.choice(trt_vals, trt_vals.size).mean()
               - RNG.choice(ctrl_vals, ctrl_vals.size).mean())
print(f"bootstrap mean diff: {boot.mean():+.4%}")
print(f"bootstrap 95% CI   : [{np.percentile(boot,2.5):+.4%}, "
      f"{np.percentile(boot,97.5):+.4%}]")
print(f"P(diff > 0)        : {(boot>0).mean():.2%}")

# ---------------------------------------------------------------- segments
line("8. SEGMENT ANALYSIS BY COUNTRY (+ Bonferroni)")
countries = pd.read_csv("data/countries.csv")
m = clean.merge(countries, on="user_id", how="inner")
print(f"merged rows: {len(m):,}   countries: {sorted(m.country.unique())}")
rows = []
for c in sorted(m.country.unique()):
    sub = m[m.country == c]
    a = sub[sub.group=="treatment"]["converted"]
    b = sub[sub.group=="control"]["converted"]
    z_c, p_c = proportions_ztest([a.sum(), b.sum()], [a.count(), b.count()])
    rows.append([c, len(sub), b.mean(), a.mean(), a.mean()-b.mean(), p_c])
seg = pd.DataFrame(rows, columns=["country","n","ctrl_rate","trt_rate","diff","p_raw"])
seg["p_bonferroni"] = (seg.p_raw * len(seg)).clip(upper=1)
seg["sig_5pct"] = seg.p_bonferroni < ALPHA
print(seg.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------- peeking
line("9. PEEKING DEMONSTRATION (cumulative p-value over time)")
d = clean.sort_values("timestamp").reset_index(drop=True)
d["is_trt"] = (d.group == "treatment").astype(int)
# sample checkpoints across the experiment
checkpoints = np.linspace(0.05, 1.0, 20)
peek = []
for frac in checkpoints:
    cut = d.iloc[: int(len(d)*frac)]
    a = cut[cut.group=="treatment"]["converted"]
    b = cut[cut.group=="control"]["converted"]
    if a.count() and b.count():
        _, pv = proportions_ztest([a.sum(), b.sum()], [a.count(), b.count()])
        peek.append([frac, pv])
peek = pd.DataFrame(peek, columns=["frac","p"])
ever_sig = (peek.p < ALPHA).any()
print(f"checkpoints where p dipped below 0.05 at least once: {ever_sig}")
print(f"final p: {peek.p.iloc[-1]:.4f}")
print(peek.head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# business framing numbers
line("10. BUSINESS TRANSLATION")
monthly_visitors = 100_000
delta = abs_lift
print(f"At {monthly_visitors:,} monthly visitors, the point estimate implies "
      f"{delta*monthly_visitors:+,.0f} conversions/month,")
print(f"but the 95% CI spans [{ci_low*monthly_visitors:+,.0f}, "
      f"{ci_high*monthly_visitors:+,.0f}] -> direction not even certain.")

# persist key numbers
import json
results = dict(
    n_raw=len(df), n_clean=len(clean), mismatches=len(mismatch),
    n_ctrl=int(n_ctrl), n_trt=int(n_trt), srm_p=float(p_srm),
    p_ctrl=float(p_ctrl), p_trt=float(p_trt), abs_lift=float(abs_lift),
    rel_lift=float(rel_lift), z=float(z), p_one=float(p_val),
    p_two=float(p_val2), ci_low=float(ci_low), ci_high=float(ci_high),
    cohens_h=float(cohens_h), power_obs=float(power_obs),
    n_needed=float(n_needed), boot_p_pos=float((boot>0).mean()),
)
with open("reports/results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nsaved -> reports/results.json")
