import unittest

import numpy as np

import mechanisms


class FormationMetricTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[-.56, 8.], [.84, 9.5], [-.56, 11.],
                                [.84, 12.5], [-.56, 14.]])

    def test_graph_metric_is_invariant_to_similarity_transforms(self):
        rotation = np.array([[0., -1.], [1., 0.]])
        result, _ = mechanisms.graph_cost(
            (1.7 * self.points @ rotation + np.array([8., -11.]))[None],
            mechanisms.graph_matrix(self.points),
        )
        self.assertLess(float(result[0]), 1e-16)

    def test_graph_gradient_matches_directional_difference(self):
        rng = np.random.default_rng(42)
        points = self.points[None] + rng.normal(0., .1, (3, 5, 2))
        direction = rng.normal(size=points.shape)
        target = mechanisms.graph_matrix(self.points)
        _, gradient = mechanisms.graph_cost(points, target)
        plus, _ = mechanisms.graph_cost(points + 1e-6 * direction, target)
        minus, _ = mechanisms.graph_cost(points - 1e-6 * direction, target)
        np.testing.assert_allclose(
            np.sum(gradient * direction, axis=(1, 2)),
            (plus - minus) / 2e-6, atol=1e-8,
        )


if __name__ == "__main__":
    unittest.main()
