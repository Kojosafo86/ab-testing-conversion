# A/B Test Analysis — Landing-Page Conversion

End-to-end analysis of a randomised controlled experiment testing whether a
redesigned e-commerce landing page increases conversion. Built as a portfolio
piece demonstrating the **full experimentation workflow** a data team follows —
not just a single hypothesis test.

**Author:** Kojo Safo · DataWize Analytics
**Stack:** Python · pandas · statsmodels · scipy · matplotlib

---

## TL;DR — the recommendation

> **Do not ship the new page.** Across ~290k users, the new page converted at
> **11.88%** vs the old page's **12.04%** — if anything *worse*. The difference
> is not statistically significant (two-sided p = 0.19), the 95% CI for the
> difference **[−0.39%, +0.08%]** straddles zero, and a bootstrap agrees. There
> is no winning segment. Keep the old page.

The more interesting finding for stakeholders: the experiment had only **~26%
power** for the observed effect, so "not significant" here means *underpowered
for small lifts*, **not** *proven equal* — a distinction most analyses skip.

---

## What this project demonstrates

| Stage | Technique |
|-------|-----------|
| Hypothesis framing | Pre-registered $H_0/H_1$, $\alpha$ = 0.05; decision rule on the one-sided test (did the new page do *better*?) |
| Data quality | Group/landing-page consistency check, de-duplication |
| Experiment validation | **Sample-Ratio-Mismatch (SRM)** chi-square test |
| Effect size | Absolute & relative lift, Cohen's *h* |
| Power analysis | Required sample size + retrospective achieved power |
| Significance test | Two-proportion z-test (one- & two-sided) + difference CI |
| Robustness | 10,000-resample **bootstrap** CI |
| Segmentation | Per-country tests with **Bonferroni** correction; Simpson's-paradox check |
| Pitfall demo | **Peeking** simulation — false-positive rate vs number of looks |
| Decision | Statistics translated into ship/don't-ship + business impact |

---

## Key figures

| | |
|---|---|
| ![Conversion by group](figures/01_conversion_by_group.png) | ![Power curve](figures/02_power_curve.png) |
| ![Bootstrap](figures/03_bootstrap.png) | ![Forest plot](figures/04_forest.png) |

![Peeking](figures/05_peeking.png)

---

## Repository structure

```
ab-testing-conversion/
├── notebooks/
│   └── ab_test_analysis.ipynb     # main analysis (executed, renders on GitHub)
├── src/
│   ├── analysis.py                # standalone analysis script
│   └── build_notebook.py          # reproducibly rebuilds the notebook
├── data/
│   ├── ab_data.csv                # 294,478 user records
│   ├── countries.csv              # user_id -> country lookup
│   └── README.md                  # data provenance & dictionary
├── figures/                       # exported charts (PNG)
├── reports/
│   ├── results.json               # machine-readable key results
│   └── ab_test_report.html        # one-page executive summary
├── requirements.txt
└── README.md
```

---

## Reproduce

```bash
# from the project root, in a Python 3.10+ environment
pip install -r requirements.txt

# option A: run the standalone script (prints every number)
python src/analysis.py

# option B: rebuild and re-execute the notebook from scratch
python src/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/ab_test_analysis.ipynb
```

All randomness is seeded (`numpy.random.default_rng(42)`), so results are
fully reproducible.

---

## Headline numbers

| Metric | Control (old) | Treatment (new) |
|--------|--------------:|----------------:|
| Users | 145,274 | 145,310 |
| Conversion rate | 12.04% | 11.88% |
| Relative lift | — | **−1.31%** |

- **SRM check:** 49.99 / 50.01 split, p = 0.95 → randomisation healthy
- **z-test:** z = −1.31 → fail to reject $H_0$ either way.
  The pre-registered decision rule is one-sided (H₁: new page converts *better*): one-sided p = 0.91,
  because the new page actually converted slightly worse. The two-sided p = 0.19 is reported
  alongside it to show there is no significant difference in *either* direction.
- **95% CI (new − old):** [−0.39%, +0.08%]
- **Cohen's *h*:** −0.005 (negligible)
- **Power for observed effect:** 26%; n needed for a 2% relative lift ≈ 289k/group

### Segment check — by country

| Country | Users | Old page | New page | Difference | p (raw) | p (Bonferroni) |
|---------|------:|---------:|---------:|-----------:|--------:|---------------:|
| US | 203,619 | 12.06% | 11.85% | −0.22 pts | 0.13 | 0.40 |
| UK | 72,466 | 12.00% | 12.12% | +0.11 pts | 0.63 | 1.00 |
| CA | 14,499 | 11.88% | 11.19% | −0.69 pts | 0.19 | 0.58 |

No country shows a significant effect after correcting for three comparisons, so
there is no segment where shipping the new page would be justified.

### What this means for the business

A ~12% baseline means a genuine 2% relative lift would be worth pursuing, but
detecting it needs roughly 289k users *per group* — about double this test.
The practical next step is not to re-run the same design, but to test a bolder
change (larger expected effect) or plan a longer test sized for the lift that
would actually pay for the redesign.

---

## Data

Real public landing-page experiment (Udacity Data Analyst Nanodegree dataset),
294,478 user records spanning 2017-01-02 to 2017-01-24. See
[`data/README.md`](data/README.md) for the full data dictionary and source.

---

*Part of the DataWize Analytics portfolio.*
