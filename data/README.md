# Data

## Source
Public landing-page A/B-test dataset from the Udacity Data Analyst Nanodegree
("Analyze A/B Test Results" project). It records a randomised experiment by an
e-commerce site comparing an existing landing page against a redesign.

## Files

### `ab_data.csv` — 294,478 rows
| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | Unique user identifier |
| `timestamp` | datetime | When the user hit the page (2017-01-02 to 2017-01-24) |
| `group` | str | Assigned arm: `control` or `treatment` |
| `landing_page` | str | Page actually served: `old_page` or `new_page` |
| `converted` | int | Outcome: `1` if the user converted, else `0` |

### `countries.csv` — 290,584 rows
| Column | Type | Description |
|--------|------|-------------|
| `user_id` | int | Joins to `ab_data.csv` |
| `country` | str | User country: `US`, `UK`, or `CA` |

## Known data-quality issues (handled in the analysis)
- **1.32%** of rows (3,893) have a `group` that does not match `landing_page`
  (e.g. `treatment` served `old_page`). These are ambiguous assignments and are
  dropped before analysis.
- One `user_id` appears twice after cleaning; the duplicate is removed.

Clean analysis dataset: **290,584** users.
