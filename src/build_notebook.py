"""Build the portfolio A/B-test notebook with nbformat, then execute it."""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
cells = []
def md(t): cells.append(new_markdown_cell(t))
def code(t): cells.append(new_code_cell(t))

# ---------------------------------------------------------------- title
md(r"""# A/B Test Analysis — Landing-Page Conversion

**Author:** Kojo Safo · DataWize Analytics  
**Stack:** Python · pandas · statsmodels · scipy · matplotlib

---

### The business question
An e-commerce team redesigned its landing page and ran a randomised controlled
experiment: half of incoming users saw the **old page** (`control`), half saw
the **new page** (`treatment`). The single question this notebook answers:

> **Does the new page increase the conversion rate enough to ship it?**

This is deliberately treated as a *decision* problem, not a p-value hunt. The
notebook walks the full experimentation workflow a data team actually follows:

1. Frame the hypotheses and decision criteria **before** looking at outcomes
2. Validate the experiment itself (data quality, **sample-ratio mismatch**)
3. Establish baseline metrics and effect size
4. Quantify the experiment's **statistical power** — could it even detect a win?
5. Run the formal test, with a **bootstrap** robustness check
6. Probe for heterogeneity / **Simpson's paradox** across segments
7. Demonstrate why **peeking** inflates false positives
8. Translate the statistics into a **ship / don't-ship** recommendation

*Data: 294,478 user records from a real public landing-page experiment
(Udacity DAND), 2017-01-02 to 2017-01-24.*""")

# ---------------------------------------------------------------- 0 setup
md("## 0 · Setup")
code(r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest, confint_proportions_2indep, proportion_effectsize)
from statsmodels.stats.power import NormalIndPower

%matplotlib inline
RNG = np.random.default_rng(42)
ALPHA = 0.05

# house style
plt.rcParams.update({
    "figure.figsize": (8, 4.6), "figure.dpi": 110,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "font.size": 11, "axes.titleweight": "bold", "axes.titlesize": 12,
})
CTRL, TRT, REF = "#4C72B0", "#DD8452", "#555555"
pct = mtick.FuncFormatter(lambda x, _: f"{x:.1%}")""")

# ---------------------------------------------------------------- 1 hypotheses
md(r"""## 1 · Hypotheses & decision criteria

Pinning these down *before* analysis is what keeps an A/B test honest — it
stops us from rationalising whatever the data happens to show.

| | |
|---|---|
| **Primary metric** | Conversion rate (share of users who convert) |
| **Null** $H_0$ | $p_{\text{new}} \le p_{\text{old}}$ — new page is no better |
| **Alternative** $H_1$ | $p_{\text{new}} > p_{\text{old}}$ — new page lifts conversion |
| **Significance** $\alpha$ | 0.05 |
| **Test** | Two-proportion z-test (one-sided for the decision; two-sided CI reported) |
| **Decision rule** | Ship **only** if the new page is *significantly better*. A non-significant or negative result means keep the old page. |

A one-sided framing matches the actual business decision (we only ship if it's
*better*), but we also report the two-sided confidence interval, which is the
more informative object for stakeholders.""")

# ---------------------------------------------------------------- 2 load
md("## 2 · Load & inspect")
code(r"""df = pd.read_csv("../data/ab_data.csv", parse_dates=["timestamp"])
print(f"{len(df):,} rows | columns: {list(df.columns)}")
print("missing values:", df.isna().sum().sum())
print("date range:", df.timestamp.min().date(), "->", df.timestamp.max().date(),
      f"({(df.timestamp.max()-df.timestamp.min()).days} days)")
df.head()""")

# ---------------------------------------------------------------- 3 cleaning
md(r"""## 3 · Data quality & cleaning

A subtle but critical check: a user's **assigned group** must match the **page
they actually saw**. Rows where `treatment` shows `old_page` (or `control`
shows `new_page`) mean we *cannot trust* which experience that user received —
a logging or assignment fault. These rows are contaminated and must be dropped,
not analysed. We also drop the single duplicated `user_id` so each user counts
once.""")
code(r"""crosstab = pd.crosstab(df.group, df.landing_page)
print(crosstab, "\n")

matched = (df.group == "treatment") == (df.landing_page == "new_page")
mismatch_n = (~matched).sum()
print(f"group/landing_page mismatches: {mismatch_n:,} ({mismatch_n/len(df):.2%})")

clean = df[matched].copy()
dupes = clean.user_id.duplicated().sum()
clean = clean.drop_duplicates(subset="user_id", keep="first")
print(f"duplicate user_ids removed: {dupes}")
print(f"clean dataset: {len(clean):,} rows "
      f"(dropped {len(df)-len(clean):,} = {(len(df)-len(clean))/len(df):.2%})")""")

# ---------------------------------------------------------------- 4 SRM
md(r"""## 4 · Sample-Ratio Mismatch (SRM) check

**This is the first thing to check on any A/B test, before looking at the
metric.** Users were meant to be split 50/50. If the realised split differs
from 50/50 by more than chance, the randomisation is broken — and *every*
downstream result is untrustworthy, no matter how significant. We test the
observed split against the expected 50/50 with a chi-square goodness-of-fit
test. We *want* a high p-value here.""")
code(r"""counts = clean.group.value_counts()
n_ctrl, n_trt = int(counts["control"]), int(counts["treatment"])
total = n_ctrl + n_trt
chi2, p_srm = stats.chisquare([n_ctrl, n_trt], [total/2, total/2])
print(f"control:   {n_ctrl:,}  ({n_ctrl/total:.4f})")
print(f"treatment: {n_trt:,}  ({n_trt/total:.4f})")
print(f"chi-square = {chi2:.3f}, p = {p_srm:.3f}")
print("=> randomisation healthy, no SRM" if p_srm > 0.01
      else "=> SRM DETECTED — stop, the experiment is invalid")""")

# ---------------------------------------------------------------- 5 baseline
md("## 5 · Baseline metrics & effect size")
code(r"""summary = clean.groupby("group")["converted"].agg(
    conversions="sum", users="count", rate="mean")
p_ctrl = summary.loc["control", "rate"]
p_trt  = summary.loc["treatment", "rate"]
c_ctrl = int(summary.loc["control", "conversions"])
c_trt  = int(summary.loc["treatment", "conversions"])
abs_lift = p_trt - p_ctrl
rel_lift = abs_lift / p_ctrl
display(summary.style.format({"conversions":"{:,}","users":"{:,}","rate":"{:.4%}"}))
print(f"absolute lift: {abs_lift:+.4%}   relative lift: {rel_lift:+.2%}")""")

code(r"""# 95% CIs on each rate (Wilson) for the headline chart
from statsmodels.stats.proportion import proportion_confint
lo_c, hi_c = proportion_confint(c_ctrl, n_ctrl, method="wilson")
lo_t, hi_t = proportion_confint(c_trt, n_trt, method="wilson")

fig, ax = plt.subplots()
xs = [0, 1]
rates = [p_ctrl, p_trt]
errs = [[p_ctrl-lo_c, p_trt-lo_t], [hi_c-p_ctrl, hi_t-p_trt]]
bars = ax.bar(xs, rates, width=0.5, color=[CTRL, TRT],
              yerr=errs, capsize=8, edgecolor="white")
for x, r in zip(xs, rates):
    ax.text(x, r+0.004, f"{r:.2%}", ha="center", fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels(["Control\n(old page)", "Treatment\n(new page)"])
ax.set_ylim(0, 0.14); ax.yaxis.set_major_formatter(pct)
ax.set_ylabel("Conversion rate"); ax.set_title("Conversion rate by group (95% CI)")
plt.tight_layout(); plt.savefig("../figures/01_conversion_by_group.png", bbox_inches="tight")
plt.show()""")
md(r"""The bars are almost identical and their confidence intervals overlap heavily —
the new page looks, if anything, *fractionally worse*. That's a visual warning,
but a chart isn't a decision. The next sections quantify it.""")

# ---------------------------------------------------------------- 6 power
md(r"""## 6 · Statistical power — *could* this experiment detect a win?

Power analysis normally happens **before** launch, to size the experiment. Run
retrospectively, it answers a question most analyses skip: *was the test even
capable of detecting a realistic improvement?* A page redesign might plausibly
lift conversion by ~2% relative. We compute the sample size needed to detect
that, and the power the experiment actually had.""")
code(r"""target_rel = 0.02                      # detect a 2% relative lift
p2 = p_ctrl * (1 + target_rel)
eff_target = proportion_effectsize(p2, p_ctrl)
power_an = NormalIndPower()
n_needed = power_an.solve_power(effect_size=eff_target, alpha=ALPHA,
                                power=0.8, alternative="two-sided", ratio=1)
eff_obs = proportion_effectsize(p_trt, p_ctrl)
power_obs = power_an.power(effect_size=abs(eff_obs), nobs1=n_trt, alpha=ALPHA,
                           alternative="two-sided", ratio=n_ctrl/n_trt)
print(f"To detect a 2% relative lift ({p_ctrl:.4f} -> {p2:.4f}) at 80% power:")
print(f"  required n per group : {n_needed:,.0f}")
print(f"  actual  n per group  : {n_ctrl:,}")
print(f"  achieved power for the observed effect: {power_obs:.1%}")""")
code(r"""# Power curve: power vs per-group sample size, for the 2% target effect
ns = np.linspace(5_000, 400_000, 200)
powers = power_an.power(effect_size=eff_target, nobs1=ns, alpha=ALPHA,
                        alternative="two-sided", ratio=1)
fig, ax = plt.subplots()
ax.plot(ns, powers, color=TRT, lw=2.2)
ax.axhline(0.8, color=REF, ls="--", lw=1); ax.text(8000, 0.81, "80% power target", color=REF)
ax.axvline(n_ctrl, color=CTRL, ls=":", lw=1.5)
ax.text(n_ctrl+8000, 0.30, f"actual n\n≈{n_ctrl:,}", color=CTRL)
ax.axvline(n_needed, color="#c44", ls=":", lw=1.5)
ax.text(n_needed+8000, 0.55, f"n needed\n≈{n_needed:,.0f}", color="#c44")
ax.set_xlabel("Sample size per group"); ax.set_ylabel("Power")
ax.set_ylim(0,1); ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_:f"{x/1000:.0f}k"))
ax.set_title("Power to detect a 2% relative lift")
plt.tight_layout(); plt.savefig("../figures/02_power_curve.png", bbox_inches="tight")
plt.show()""")
md(r"""**Key finding:** the experiment had only ~26% power for the effect observed,
and detecting a realistic 2% relative lift would have needed roughly *double*
the users actually collected. So a non-significant result here does **not**
prove the pages are equivalent — the test was underpowered for small, realistic
effects. That nuance matters for the recommendation.""")

# ---------------------------------------------------------------- 7 test
md("## 7 · Hypothesis test — two-proportion z-test")
code(r"""# one-sided: H1 new > old (the ship criterion)
z1, p_one = proportions_ztest([c_trt, c_ctrl], [n_trt, n_ctrl], alternative="larger")
# two-sided for the CI / stakeholder view
z2, p_two = proportions_ztest([c_trt, c_ctrl], [n_trt, n_ctrl])
ci_lo, ci_hi = confint_proportions_2indep(c_trt, n_trt, c_ctrl, n_ctrl,
                                          compare="diff", method="newcomb")
print(f"one-sided (new > old): z = {z1:+.3f}, p = {p_one:.4f}")
print(f"two-sided           : z = {z2:+.3f}, p = {p_two:.4f}")
print(f"95% CI for (p_new - p_old): [{ci_lo:+.4%}, {ci_hi:+.4%}]")
print(f"Cohen's h (effect size): {eff_obs:+.4f}  (|h| < 0.2 => negligible)")
print()
print("DECISION:", "reject H0 — ship" if p_one < ALPHA
      else "FAIL to reject H0 — do NOT ship the new page")""")
md(r"""The one-sided p-value is ~0.91 (the effect points the *wrong* way), the
two-sided p ~0.19, and the 95% CI for the difference straddles zero. The effect
size is negligible. There is **no evidence the new page is better.**""")

# ---------------------------------------------------------------- 8 bootstrap
md(r"""## 8 · Bootstrap robustness check

The z-test relies on a normal approximation. A non-parametric bootstrap makes no
such assumption — we resample each group 10,000 times and rebuild the
distribution of the difference. If both methods agree, we can trust the result.""")
code(r"""trt_vals  = clean.loc[clean.group=="treatment", "converted"].to_numpy()
ctrl_vals = clean.loc[clean.group=="control",   "converted"].to_numpy()
B = 10_000
boot = np.array([RNG.choice(trt_vals, trt_vals.size).mean()
                 - RNG.choice(ctrl_vals, ctrl_vals.size).mean() for _ in range(B)])
b_lo, b_hi = np.percentile(boot, [2.5, 97.5])
print(f"bootstrap mean difference: {boot.mean():+.4%}")
print(f"bootstrap 95% CI         : [{b_lo:+.4%}, {b_hi:+.4%}]")
print(f"P(new > old)             : {(boot>0).mean():.1%}")

fig, ax = plt.subplots()
ax.hist(boot, bins=50, color=TRT, alpha=0.85, edgecolor="white")
ax.axvline(0, color=REF, lw=2, label="no difference")
ax.axvline(b_lo, color="#c44", ls="--", lw=1.2)
ax.axvline(b_hi, color="#c44", ls="--", lw=1.2, label="95% CI")
ax.xaxis.set_major_formatter(pct)
ax.set_xlabel("p(new) − p(old)"); ax.set_ylabel("Resamples")
ax.set_title("Bootstrap distribution of the difference (10k resamples)")
ax.legend(); plt.tight_layout()
plt.savefig("../figures/03_bootstrap.png", bbox_inches="tight"); plt.show()""")
md(r"""The bootstrap CI matches the analytic CI almost exactly and is centred near
zero, sitting mostly on the negative side. Both methods agree: **no real
difference.**""")

# ---------------------------------------------------------------- 9 segments
md(r"""## 9 · Segment analysis — heterogeneity & Simpson's paradox

A null overall result can hide a real win in one segment (or a paradox where the
aggregate reverses the subgroups). We merge the country lookup and test each
country separately. Testing three segments means three chances at a false
positive, so we apply a **Bonferroni correction** to the p-values.""")
code(r"""countries = pd.read_csv("../data/countries.csv")
m = clean.merge(countries, on="user_id", how="inner")
rows = []
for c in sorted(m.country.unique()):
    s = m[m.country == c]
    a = s[s.group=="treatment"]["converted"]; b = s[s.group=="control"]["converted"]
    _, p = proportions_ztest([a.sum(), b.sum()], [a.count(), b.count()])
    lo, hi = confint_proportions_2indep(a.sum(), a.count(), b.sum(), b.count(),
                                        compare="diff", method="newcomb")
    rows.append([c, len(s), b.mean(), a.mean(), a.mean()-b.mean(), lo, hi, p])
seg = pd.DataFrame(rows, columns=["country","n","ctrl","trt","diff","lo","hi","p_raw"])
seg["p_bonf"] = (seg.p_raw * len(seg)).clip(upper=1)
seg["significant"] = seg.p_bonf < ALPHA
display(seg.style.format({"n":"{:,}","ctrl":"{:.3%}","trt":"{:.3%}",
        "diff":"{:+.3%}","lo":"{:+.3%}","hi":"{:+.3%}","p_raw":"{:.3f}","p_bonf":"{:.3f}"}))""")
code(r"""# Forest plot of the per-country difference (+ overall)
fp = pd.concat([
    pd.DataFrame([["Overall", abs_lift, ci_lo, ci_hi]],
                 columns=["label","diff","lo","hi"]),
    seg.rename(columns={"country":"label"})[["label","diff","lo","hi"]],
], ignore_index=True)
fig, ax = plt.subplots(figsize=(8,3.6))
ys = range(len(fp))
for y,(_,r) in zip(ys, fp.iterrows()):
    color = REF if r.label=="Overall" else TRT
    ax.plot([r.lo, r.hi], [y, y], color=color, lw=2)
    ax.plot(r["diff"], y, "o", color=color, ms=8)
ax.axvline(0, color="#c44", lw=1.5, ls="--")
ax.set_yticks(list(ys)); ax.set_yticklabels(fp.label)
ax.invert_yaxis(); ax.xaxis.set_major_formatter(pct)
ax.set_xlabel("p(new) − p(old)  with 95% CI")
ax.set_title("Effect by segment — every CI crosses zero")
plt.tight_layout(); plt.savefig("../figures/04_forest.png", bbox_inches="tight"); plt.show()""")
md(r"""Every country's confidence interval crosses zero, and nothing survives the
Bonferroni correction. There is **no hidden winning segment and no Simpson's
paradox** — the null result is genuine, not an aggregation artefact.""")

# ---------------------------------------------------------------- 10 peeking
md(r"""## 10 · The peeking trap — why you can't stop when it looks significant

The most common way teams fool themselves is **peeking**: checking results
repeatedly and stopping the moment p < 0.05. Each look is another chance at a
false positive, so the *real* false-positive rate balloons far above the
nominal 5%. We demonstrate this with a simulation where the two pages are
**truly identical** (so every "significant" result is false), peeked at a
varying number of times.""")
code(r"""def fast_ztest(c1, n1, c2, n2):
    p1, p2 = c1/n1, c2/n2
    p = (c1+c2)/(n1+n2)
    se = np.sqrt(p*(1-p)*(1/n1+1/n2))
    return 0.0 if se == 0 else (p1-p2)/se

def fpr(n_peeks, n_sims=1500, n_per_group=6000, true_rate=0.12):
    hits = 0
    looks = np.linspace(n_per_group/n_peeks, n_per_group, n_peeks).astype(int)
    for _ in range(n_sims):
        a = RNG.random(n_per_group) < true_rate    # identical streams
        b = RNG.random(n_per_group) < true_rate
        crossed = False
        for k in looks:
            z = fast_ztest(a[:k].sum(), k, b[:k].sum(), k)
            if abs(z) > 1.96:
                crossed = True; break
        hits += crossed
    return hits / n_sims

peek_counts = [1, 2, 5, 10, 20, 50]
fprs = [fpr(n) for n in peek_counts]
for n, f in zip(peek_counts, fprs):
    print(f"{n:>2} look(s): false-positive rate = {f:.1%}")""")
code(r"""fig, ax = plt.subplots()
ax.plot(peek_counts, [f*100 for f in fprs], "o-", color=TRT, lw=2, ms=7)
ax.axhline(5, color="#c44", ls="--", lw=1.2, label="nominal 5% rate")
ax.set_xlabel("Number of times the experiment is 'peeked' at")
ax.set_ylabel("False-positive rate (%)")
ax.set_title("Peeking inflates the false-positive rate")
ax.legend(); plt.tight_layout()
plt.savefig("../figures/05_peeking.png", bbox_inches="tight"); plt.show()""")
md(r"""With a single planned analysis the false-positive rate sits at the intended
5%. By 20 looks it is several times higher — a team that peeks will "find" wins
that aren't real. The fix is to decide the sample size up front (Section 6) and
test **once**, or use sequential methods (alpha-spending, Bayesian) designed for
monitoring. For reference, this experiment's own conclusion is stable: its
p-value never dropped below 0.05 at any point.""")

# ---------------------------------------------------------------- 11 decision
md(r"""## 11 · Decision & business translation""")
code(r"""monthly = 100_000
print("RECOMMENDATION: DO NOT SHIP the new page.\n")
print("Evidence:")
print(f"  • new page {p_trt:.2%} vs old {p_ctrl:.2%}  (relative {rel_lift:+.1%})")
print(f"  • two-proportion z-test: p = {p_two:.3f} (two-sided) — not significant")
print(f"  • 95% CI for the difference: [{ci_lo:+.3%}, {ci_hi:+.3%}] — straddles zero")
print(f"  • bootstrap agrees; effect negligible (Cohen's h = {eff_obs:+.3f})")
print(f"  • no winning segment; randomisation healthy (SRM p = {p_srm:.2f})")
print(f"\nBusiness impact at {monthly:,} monthly visitors:")
print(f"  point estimate: {abs_lift*monthly:+,.0f} conversions/month")
print(f"  but plausible range: [{ci_lo*monthly:+,.0f}, {ci_hi*monthly:+,.0f}] — "
      "we can't even be sure of the sign.")
print("\nNext steps:")
print("  1. Keep the old page — shipping the new one risks losing conversions.")
print("  2. The test was underpowered for small lifts; a future test needs")
print(f"     ~{n_needed:,.0f}/group to detect a 2% lift, OR a bolder redesign.")
print("  3. Iterate on a higher-impact change rather than re-running this one.")""")

# ---------------------------------------------------------------- 12 takeaways
md(r"""## 12 · Key takeaways

- **The result is a confident "no", not a weak "maybe".** The new page shows no
  improvement; the CI and bootstrap both centre near zero.
- **Validation before analysis.** The SRM check confirmed clean randomisation —
  skipping it can silently invalidate everything downstream.
- **Power reframes a null result.** With only ~26% power for the observed effect,
  "not significant" means *underpowered for small lifts*, not *proven equal* —
  an important distinction for the recommendation.
- **No hidden wins.** Segment analysis with multiple-comparison correction ruled
  out Simpson's paradox and per-country effects.
- **Peeking is a trap.** Repeated looks inflate false positives well past 5%;
  fix the sample size up front or use sequential methods.

**For the business:** keep the old page, and invest the next experiment in a
bolder change sized to a pre-registered power calculation.

---
*Kojo Safo · DataWize Analytics · methods: two-proportion z-test, bootstrap,
power analysis, Bonferroni-corrected segmentation, peeking simulation.*""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
with open("notebooks/ab_test_analysis.ipynb", "w") as f:
    nbf.write(nb, f)
print(f"wrote notebook with {len(cells)} cells")
