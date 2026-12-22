# Instagram engagement analysis · experiment report

## Question

How much of an engagement score can we recover from activity measured in the same record?

## Method

An individual undergraduate capstone. A seven-stage Python workflow combines memory optimization, behavioral clustering, regression, classification and association rules.

## Observations

A model using only activity fields matched the 12-feature model to four decimals. The three lifestyle fields alone explained only 1.33% of held-out variance.

## Full-data run

The analysis used 1,547,896 rows from `instagram_users_lifestyle.csv`, part of [Social Media User Analysis](https://www.kaggle.com/datasets/rockyt07/social-media-user-analysis) by rockyt07 on Kaggle. See [input file and checksum](../DATA.md). Reading the 13 analysis columns first reduced the scope of preprocessing. Numeric downcasting reduced the measured frame size from 153.52 to 41.33 MiB. These figures exclude working arrays.

1. Standardize five activity variables and fit five MiniBatch K-means clusters. The descriptive labels follow a greedy assignment to cluster means. They are hypotheses about groups.
2. Inspect collinearity using 50,000 rows. Daily active minutes had a variance inflation factor of 54.87. Individual linear coefficients are sensitive to correlated inputs.
3. Compare linear regression and boosted trees using the same 80/20 random split and seed 42. The target is `user_engagement_score`.

| Model or input group | RMSE | R² |
|---|---:|---:|
| Linear regression, all 12 fields | 1.4669 | 0.3467 |
| XGBoost, all 12 fields | 0.0346 | 0.9996 |
| XGBoost, nine activity fields | 0.0346 | 0.9996 |
| XGBoost, age, sleep and exercise | 1.8028 | 0.0133 |

![Held-out comparison](ablation.png)

The ablation uses 100 trees of depth six, a learning rate of 0.1 and histogram splits. The score may itself derive from current activity. Before framing this as forecasting, obtain its definition and evaluate on later observations.

## Classification and co-occurrence

The classes use the training set’s 33rd and 66th percentiles. On the 300,000-row comparison sample, random forest scored 79% accuracy and XGBoost 80%. The separate full-input XGBoost run evaluated 309,580 rows. F1 was 0.81 for low, 0.71 for medium and 0.90 for high engagement. The middle group merits the most attention.

FP-Growth used 200,000 sampled rows and six upper-quartile flags. The combination of high time and heavy reel viewing co-occurred with the four remaining flags at 5.95% support, 34.10% confidence and 4.72 lift. This association provides no evidence that changing one behavior causes the others.

## Reproduction notes

The archived course log reported R² of 0.3095 and 0.9937 for the linear and boosted regressors. The rerun above differs. The earlier dependency versions and Kaggle release number remain unverified. The release uses train-only class thresholds and requires XGBoost for feature importance. The added feature-group comparison is a retrospective diagnostic.

Running without a CSV produces a different experiment. On the 6,000-row synthetic demo the linear and boosted models scored R² of 0.8631 and 0.9165. See [data notes](../DATA.md).

## Limits

The score formula and sampling process remain unverified. A random split measures reconstruction of the recorded score. It cannot establish future behavior or a causal effect.

## Reproduce

The default run generates 6,000 fictitious rows, prints metrics and writes figures to `outputs/`. Run `python ablation.py` afterwards to compare feature groups on that run. For the original experiment, see [data notes](../DATA.md).

[Setup and test commands](../README.md)
