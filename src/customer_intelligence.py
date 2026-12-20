"""Customer segmentation and retrospective basket anomaly evaluation."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler


BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
BASKET = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def dunn_index(distances, labels):
    """Use point distances in the same condensed pair order for both masks."""
    separate = pdist(labels[:, None], metric="hamming").astype(bool)
    largest_diameter = distances[~separate].max()
    assert largest_diameter > 0
    return float(distances[separate].min() / largest_diameter)


def segment_customers(customers):
    original = customers[BEHAVIOUR]
    assert customers.customer_id.is_unique and not original.isna().any().any()
    x = StandardScaler().fit_transform(original)
    distances = pdist(x, metric="euclidean")
    models, scores = {}, []
    for k in range(2, 8):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        models[k] = model
        scores.append((k, model.inertia_, dunn_index(distances, model.labels_)))

    # At the elbow, adding another cluster reduces WCSS much less than before.
    reductions = -np.diff([row[1] for row in scores])
    elbow_index = 1 + int(np.argmax(reductions[:-1] - reductions[1:]))
    chosen = scores[elbow_index][0]
    if chosen != max(scores, key=lambda row: row[2])[0]:
        raise ValueError("Elbow and Dunn index disagree. Review the cluster choice.")
    model = models[chosen]
    groups = original.groupby(model.labels_)
    profiles = groups.mean().sort_values("monthly_orders")
    profiles.insert(0, "size", groups.size())
    assert profiles["size"].sum() == len(customers)

    pca = PCA(n_components=4, svd_solver="full", random_state=42).fit(x)
    ratios = pca.explained_variance_ratio_
    assert abs(ratios.sum() - 1) <= 1e-6
    needed = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
    # Centroids are already standardized. Preserve the profile order in the PCA table.
    centers = model.cluster_centers_[profiles.index.to_numpy()]
    coordinates = pca.transform(centers)[:, :2]
    return scores, profiles, ratios, needed, coordinates


def detection_scores(name, flagged, truth):
    tp = int(np.count_nonzero(flagged & truth))
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, flagged, average="binary", zero_division=0
    )
    return name, int(flagged.sum()), tp, precision, recall, f1


def audit_baskets(train, test, injected):
    """Evaluate the full cleaned population separately from predictive modelling."""
    orders = pd.concat([train, test], ignore_index=True)
    assert orders.order_id.is_unique and injected.order_id.is_unique
    raw = orders[BASKET]
    features = raw.fillna(raw.median())
    assert np.isfinite(features.to_numpy()).all()
    value = features.order_value_inr
    z = ((value - value.mean()) / value.std(ddof=0)).abs() > 3
    q1, q3 = value.quantile([0.25, 0.75])
    spread = q3 - q1
    iqr = ~value.between(q1 - 1.5 * spread, q3 + 1.5 * spread)
    forests = {}
    for level in (0.005, 0.01, 0.02):
        forest = IsolationForest(n_estimators=100, contamination=level, random_state=42)
        forests[level] = forest.fit_predict(features) == -1

    # Truth labels are used only for scoring after every flag has been computed.
    truth = orders.order_id.isin(injected.order_id).to_numpy()
    assert truth.sum() == len(injected)
    methods = [
        detection_scores("Absolute z-score above 3", z.to_numpy(), truth),
        detection_scores("IQR fences", iqr.to_numpy(), truth),
        detection_scores("Isolation Forest (0.010)", forests[0.01], truth),
    ]
    sensitivity = [detection_scores(f"{level:.3f}", mask, truth)
                   for level, mask in forests.items()]
    assert methods[-1][1:] == sensitivity[1][1:]
    return {
        "count": len(orders), "positives": int(truth.sum()),
        "training_skew": train.order_value_inr.skew(),
        "combined_skew": value.skew(), "methods": methods, "sensitivity": sensitivity,
    }
