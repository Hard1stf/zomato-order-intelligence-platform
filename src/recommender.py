"""Item-based rating prediction for the independent restaurant panel."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split


class ItemRecommender:
    def __init__(self, ratings):
        """Build the entire fit from the supplied ratings only."""
        matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
        self.global_mean = float(ratings["rating"].mean())
        self.means = matrix.mean(axis=1)
        self.known = matrix.notna()
        self.centered = matrix.sub(self.means, axis=0).fillna(0.0)
        self.items = matrix.columns
        self.similarity = cosine_similarity(self.centered.to_numpy().T)
        assert np.isfinite(self.similarity).all()

    def predict(self, user, item):
        """Predict from at most ten previously rated positive neighbours."""
        if user not in self.means.index:
            return self.global_mean
        mean = self.means.at[user]
        if item not in self.items:
            return mean
        similarities = self.similarity[self.items.get_loc(item)]
        # A known rating equal to the user's mean still counts in the denominator.
        rated = self.known.loc[user].to_numpy()
        candidates = np.flatnonzero(rated & (similarities > 0) & (self.items != item))
        if len(candidates) == 0:
            return mean
        # Sort by descending similarity, then by ascending restaurant ID.
        order = np.lexsort((self.items.to_numpy()[candidates], -similarities[candidates]))
        neighbours = candidates[order[:10]]
        weights = similarities[neighbours]
        offsets = self.centered.loc[user].to_numpy()[neighbours]
        return float(mean + (weights @ offsets) / np.abs(weights).sum())

    def top_five(self, user):
        seen = set(self.items[self.known.loc[user]]) if user in self.known.index else set()
        predictions = [(int(i), self.predict(user, i)) for i in self.items if i not in seen]
        predictions.sort(key=lambda pair: (-round(pair[1], 6), pair[0]))
        return predictions[:5]


def evaluate_ratings(ratings):
    """Separate held-out evaluation from the all-ratings recommendation fit."""
    keys = ["user_id", "restaurant_id"]
    assert not ratings.duplicated(keys).any()
    assert ratings["rating"].between(1, 5).all()
    users, items = (ratings[key].nunique() for key in keys)
    sparsity = 1 - len(ratings) / (users * items)
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    assert train.index.intersection(test.index).empty
    model = ItemRecommender(train)
    predictions = np.array([model.predict(u, i) for u, i in test[keys].itertuples(index=False, name=None)])
    actual = test["rating"].to_numpy()
    global_rmse = np.sqrt(np.mean((actual - model.global_mean) ** 2))
    item_rmse = np.sqrt(np.mean((actual - predictions) ** 2))
    assert np.isfinite([global_rmse, item_rmse]).all()

    # Refit only after recording both errors. Held-out ratings now count as seen.
    full = ItemRecommender(ratings)
    lists = {}
    for user in (1, 2, 3):
        picks = full.top_five(user)
        ids = {item for item, value in picks}
        seen = set(ratings.loc[ratings.user_id == user, "restaurant_id"])
        assert len(ids) == 5 and ids.isdisjoint(seen)
        lists[user] = picks

    return {
        "users": users, "items": items, "sparsity": sparsity,
        "train": len(train), "test": len(test), "mean": model.global_mean,
        "global_rmse": global_rmse, "item_rmse": item_rmse, "lists": lists,
    }
