# Part C: Customer Intelligence

## Customer segments

K-Means used 1,800 customers, 10 initializations per K and seed 42. Monthly orders, average order value, promotional share and late-night share were standardized so that rupee amounts would not dominate the distances. WCSS is the within-cluster sum of squares. The Dunn index divides the smallest Euclidean distance between points in different groups by the largest distance within a group.

| K | WCSS | Dunn index |
| --- | --- | --- |
| 2 | 3,587.0425 | 0.17404772 |
| 3 | 900.6426 | 0.33418249 |
| 4 | 811.7905 | 0.01084212 |
| 5 | 741.7513 | 0.01376965 |
| 6 | 702.1487 | 0.02816540 |
| 7 | 667.2131 | 0.02816540 |

Choose K = 3. WCSS falls 74.89% from two to three groups, then only 9.87% from three to four. This is the largest slowdown in absolute WCSS improvement. The Dunn index also peaks at three and drops sharply at four, suggesting that the extra boundary separates customers with similar habits.

### Profiles in original units

| Segment | Customers | Monthly orders | Mean basket (INR) | Promo share | Late-night share | Proposed action |
| --- | --- | --- | --- | --- | --- | --- |
| Occasional small baskets | 842 | 3.0630 | 280.6185 | 0.100843 | 0.054454 | Test a small meal bundle after 14 days of inactivity. |
| Late-night large baskets | 338 | 5.0760 | 647.2679 | 0.150118 | 0.401598 | Reserve extra rider capacity near late-night kitchens. |
| Frequent promo users | 620 | 9.0079 | 421.3138 | 0.450790 | 0.097419 | Test a loyalty reward after five orders against a coupon-only control. |

### Principal component analysis

| Component | Explained variance ratio | Cumulative ratio |
| --- | --- | --- |
| 1 | 0.534105293 | 0.534105293 |
| 2 | 0.404573496 | 0.938678789 |
| 3 | 0.033699143 | 0.972377932 |
| 4 | 0.027622068 | 1.000000000 |

Retaining at least 95% of variance requires 3 components. The first two retain 93.8679%. Centroids below are projected from standardized space.

| Segment | PC1 | PC2 |
| --- | --- | --- |
| Occasional small baskets | -1.510578 | 0.039807 |
| Late-night large baskets | 1.433960 | 2.230463 |
| Frequent promo users | 1.269723 | -1.270023 |

PCA captures linear variation, so it can miss interactions between ordering frequency and promotion usage. A two-dimensional projection also hides some variation that may matter when deciding who should receive an offer.

## Abnormal baskets

This retrospective audit combines 11,960 distinct cleaned orders from both non-imputed partitions. Missing numeric values use pooled column medians for this audit only. No predictive model is refitted. The anomaly IDs are used only for scoring. Combined basket skewness is 10.456630.

The z-score uses the population standard deviation. The IQR rule flags values outside Q1 minus 1.5 IQR and Q3 plus 1.5 IQR. Isolation Forest uses 100 trees and seed 42 on items, basket value, distance, preparation time and rider load.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Absolute z-score above 3 | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR fences | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.010) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

### Isolation Forest sensitivity

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

### Deployment assessment

Use the z-score rule for initial review on this panel. It caught 120 of 120 injected orders with 0 false alarms. The IQR rule added 36 false alarms, and the 1% forest missed 3 anomalies. Strong skew is present: Part A training basket skewness was 10.577801. Many extreme values can pull the mean upward and inflate the standard deviation, masking unusual baskets. The results show no missed injected baskets from masking here. Check false alarms and missed cases on fresh labels before automating any intervention.

## Restaurant recommendations

The independent panel contains 19,694 ratings from 2,996 observed users across 80 restaurants. Its matrix is 91.783211% empty. Panel user IDs are separate from customer IDs.

A random 80/20 split with seed 42 kept 15,755 ratings for fitting and 3,939 for evaluation. The global training mean is 2.938432. Training user means were subtracted from observed ratings before filling missing entries with zero and computing cosine similarity between columns.

For each target, keep up to ten rated restaurants with positive similarity. Sort by descending similarity, breaking ties by smaller restaurant ID. Add the weighted sum of centered ratings divided by the sum of absolute weights to the user's mean. No positive neighbours gives the user mean. An unseen user gets the global training mean.

| Held-out predictor | RMSE |
| --- | --- |
| Global training mean | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

The item-based predictor lowers RMSE by 14.44%. Despite the sparsity, each observed user rated 6.57 restaurants on average. Pooling overlap across users lets the model use preferences shared between restaurants while retaining a fallback for users with little history.

### Top five after refitting on all ratings

Only after measuring both errors were all ratings restored. Every rated restaurant was excluded. Predicted ratings are ranked after rounding to six decimals, with smaller restaurant IDs first for ties.

| User | Rank | Restaurant | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |
