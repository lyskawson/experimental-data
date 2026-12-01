from __future__ import annotations

import unittest

import numpy as np
from cwiczenie3 import (
    CLASS_CENTERS,
    CLASS_COUNTS,
    DBSCAN_SETTINGS,
    HOURS,
    PASSED,
    analyze_clusters,
    distribution_statistics,
    fit_logistic,
    generate_datasets,
)
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import kurtosis, skew
from sklearn.datasets import make_blobs, make_circles, make_moons
from threadpoolctl import threadpool_limits


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = generate_datasets()
        with threadpool_limits(limits=1):
            cls.summary, cls.sensitivity, cls.distances, cls.assignments = analyze_clusters(
                cls.samples
            )

    def test_logistic_observations_and_unpenalized_fit(self) -> None:
        pairs = [
            (1, 0),
            (1.25, 0),
            (1.5, 0),
            (1.75, 0),
            (1.75, 0),
            (2, 0),
            (2.25, 0),
            (2.5, 1),
            (2.75, 1),
            (3, 0),
            (3.25, 1),
            (3.5, 0),
            (4, 1),
            (4.25, 1),
            (4.5, 1),
            (4.75, 1),
            (5, 1),
        ]
        np.testing.assert_array_equal(np.column_stack((HOURS, PASSED)), pairs)
        hours, passed = np.asarray(pairs).T

        def intercept(slope: float) -> float:
            return brentq(lambda b: expit(b + slope * hours).sum() - passed.sum(), -100, 100)

        def score(slope: float) -> float:
            return hours @ (expit(intercept(slope) + slope * hours) - passed)

        slope = brentq(score, 0, 5)
        beta = fit_logistic(HOURS, PASSED)
        np.testing.assert_allclose(beta, [intercept(slope), -slope], atol=1e-10, rtol=0)
        probabilities = expit(beta[0] - beta[1] * hours)
        np.testing.assert_allclose(
            np.log(probabilities / (1 - probabilities)), beta[0] - beta[1] * hours, atol=1e-12
        )

    def test_grouped_statistics_against_expanded_observations(self) -> None:
        table = np.array(
            [
                [10, 0, 6, 0, 6],
                [20, 18, 6, 6, 12],
                [30, 36, 30, 60, 30],
                [40, 42, 66, 36, 36],
                [50, 36, 30, 30, 60],
                [60, 18, 6, 12, 6],
                [70, 0, 6, 6, 0],
            ]
        )
        np.testing.assert_array_equal(
            np.column_stack((CLASS_CENTERS, *CLASS_COUNTS.values())), table
        )
        for frequencies, row in zip(
            table[:, 1:].T, distribution_statistics().itertuples(), strict=True
        ):
            with self.subTest(series=row.series):
                values = np.repeat(table[:, 0], frequencies)
                self.assertEqual(len(values), 150)
                self.assertEqual(row.N, len(values))
                mean = values.mean()
                moments = [np.mean((values - mean) ** k) for k in range(1, 5)]
                np.testing.assert_allclose(
                    [row.mean, row.C1, row.C2, row.C3, row.C4], [mean, *moments], rtol=0, atol=1e-12
                )
                self.assertAlmostEqual(row.s, values.std())
                self.assertAlmostEqual(row.g, skew(values))
                self.assertAlmostEqual(row.K, kurtosis(values, fisher=False))
                self.assertAlmostEqual(row.v_percent, 100 * values.std() / mean)

    def test_clustering_inputs_match_assignment_generators(self) -> None:
        source = make_blobs(500, random_state=170)[0]
        expected = {
            "circles": make_circles(500, factor=0.5, noise=0.05, random_state=30)[0],
            "moons": make_moons(500, noise=0.05, random_state=30)[0],
            "blobs": make_blobs(500, random_state=30)[0],
            "aniso": np.column_stack(
                (0.6 * source[:, 0] - 0.4 * source[:, 1], -0.6 * source[:, 0] + 0.8 * source[:, 1])
            ),
            "varied": make_blobs(500, cluster_std=[1, 2.5, 0.5], random_state=170)[0],
            "no_structure": np.random.RandomState(30).uniform(size=(500, 2)),
        }
        self.assertEqual(set(self.samples), set(expected))
        for name, points in expected.items():
            with self.subTest(dataset=name):
                self.assertEqual(self.samples[name].shape, (500, 2))
                np.testing.assert_allclose(self.samples[name], points, rtol=0, atol=2e-15)

    def test_dbscan_against_euclidean_neighborhood_graph(self) -> None:
        for name, points in self.samples.items():
            distance = cdist(points, points)
            minimum, radii = DBSCAN_SETTINGS[name]
            curve = np.sort(np.sort(distance, axis=1)[:, minimum - 1])
            np.testing.assert_allclose(self.distances[name], curve, atol=1e-12)
            for row in self.sensitivity.query("dataset == @name").itertuples():
                with self.subTest(dataset=name, eps=row.eps, min_samples=row.min_samples):
                    adjacent = distance <= row.eps
                    core = adjacent.sum(axis=1) >= row.min_samples
                    count, components = connected_components(csr_matrix(adjacent[core][:, core]))
                    linked = adjacent[:, core].any(axis=1)
                    self.assertEqual(row.clusters, count)
                    self.assertEqual(row.noise, np.count_nonzero(~linked))
                    if (row.eps, row.min_samples) == (radii[1], minimum):
                        result = self.summary.query("dataset == @name").iloc[0]
                        self.assertEqual((result.clusters, result.noise), (count, row.noise))
                        labels = self.assignments[name]["DBSCAN"].to_numpy()
                        np.testing.assert_array_equal(labels >= 0, linked)
                        cluster_labels = [
                            np.unique(labels[core][components == index]) for index in range(count)
                        ]
                        self.assertTrue(all(len(group) == 1 for group in cluster_labels))
                        self.assertEqual(len(np.unique(np.concatenate(cluster_labels))), count)
                        for point in np.flatnonzero(linked & ~core):
                            self.assertIn(labels[point], labels[core][adjacent[point, core]])

    def test_kmeans_assignments_match_nearest_centroids(self) -> None:
        for name, frame in self.assignments.items():
            with self.subTest(dataset=name):
                points = frame[["x1", "x2"]].to_numpy()
                np.testing.assert_array_equal(points, self.samples[name])
                errors = []
                for k in (3, 4):
                    labels = frame[f"k={k}"].to_numpy()
                    np.testing.assert_array_equal(np.unique(labels), np.arange(k))
                    centers = np.array([points[labels == label].mean(axis=0) for label in range(k)])
                    distances = cdist(points, centers, metric="sqeuclidean")
                    assigned = distances[np.arange(len(points)), labels]
                    np.testing.assert_allclose(assigned, distances.min(axis=1), atol=1e-12)
                    errors.append(assigned.sum())
                self.assertLess(errors[1], errors[0])


if __name__ == "__main__":
    unittest.main()
