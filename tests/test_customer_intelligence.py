"""Small checks for distance, scoring, neighbour selection and cold starts."""

import unittest

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from src.customer_intelligence import detection_scores, dunn_index
from src.recommender import ItemRecommender


def fit(rows):
    return ItemRecommender(pd.DataFrame(rows, columns=["user_id", "restaurant_id", "rating"]))


class CustomerIntelligenceTests(unittest.TestCase):
    def test_dunn_uses_points(self):
        # Closest points in different groups are 2 and 5. Largest diameter is 4.
        values = np.array([[0], [2], [5], [9]])
        self.assertAlmostEqual(dunn_index(pdist(values), np.array([0, 0, 1, 1])), 3 / 4)

    def test_flags_are_scored_against_truth(self):
        truth = np.array([True, True, True, False])
        flags = np.array([False, False, True, True])
        _, count, tp, precision, recall, f1 = detection_scores("sample", flags, truth)
        self.assertEqual((count, tp), (2, 1))
        np.testing.assert_allclose([precision, recall, f1], [0.5, 1 / 3, 0.4])

    def test_unknown_user_and_no_positive_neighbour(self):
        model = fit([(1, 1, 5), (1, 2, 3), (2, 3, 1)])
        self.assertAlmostEqual(model.predict(99, 1), 3.0)
        self.assertAlmostEqual(model.predict(1, 3), 4.0)
        self.assertAlmostEqual(model.predict(1, 99), 4.0)

    def test_zero_centered_rating_still_has_weight(self):
        model = fit([(1, 1, 1), (1, 2, 3), (1, 3, 5), (2, 4, 2)])
        # Replace the target row to isolate the weighting rule.
        model.similarity[3] = [-0.5, 0.25, 0.75, 1.0]
        self.assertAlmostEqual(model.predict(1, 4), 3 + 0.75 * 2)

    def test_ten_neighbour_limit_breaks_ties_by_id(self):
        rows = [(1, i, 1) for i in range(1, 11)] + [(1, 11, 5), (2, 12, 2)]
        model = fit(rows)
        model.similarity[11, :11] = 0.5
        self.assertAlmostEqual(model.predict(1, 12), 1.0)

    def test_rank_after_rounding_and_exclude_known(self):
        model = fit([(1, 1, 3)] + [(2, i, 4) for i in range(2, 8)])
        model.predict = lambda user, item: 4 + item * 1e-8
        self.assertEqual([item for item, _ in model.top_five(1)], [2, 3, 4, 5, 6])


if __name__ == "__main__":
    unittest.main()
