import math
import unittest

import numpy as np

from grid_search import (
    GridMap, astar, dijkstra, generate_map,
    h_chebyshev, h_euclidean, h_manhattan, simulate_dynamic,
)


class SearchTests(unittest.TestCase):
    def test_open_grid(self):
        gmap = GridMap(5, 5, np.ones((5, 5)), (0, 0), (3, 2))
        for eight, expected in ((False, 5), (True, 1 + 2 * math.sqrt(2))):
            heuristics = (h_euclidean, h_chebyshev) if eight else (h_manhattan, h_euclidean, h_chebyshev)
            self.assertAlmostEqual(dijkstra(gmap, eight).cost, expected)
            for heuristic in heuristics:
                result = astar(gmap, heuristic, eight)
                self.assertAlmostEqual(result.cost, expected)
                self.assertAlmostEqual(result.length, expected)

    def test_weighted_detour(self):
        weights = np.array([[1., 9., 1.], [1., 1., 1.]])
        gmap = GridMap(3, 2, weights, (0, 0), (2, 0))
        result = astar(gmap, h_manhattan)
        self.assertEqual(result.cost, 4)
        self.assertEqual(result.length, 4)
        self.assertNotIn((1, 0), result.path)

    def test_entering_cell_weight(self):
        gmap = GridMap(2, 1, np.array([[1., 3.]]), (0, 0), (1, 0))
        result = dijkstra(gmap)
        self.assertEqual(result.length, 1)
        self.assertEqual(result.cost, 3)

    def test_no_route(self):
        gmap = GridMap(3, 1, np.array([[1., np.inf, 1.]]), (0, 0), (2, 0))
        result = dijkstra(gmap)
        self.assertEqual(result.path, [])
        self.assertTrue(math.isinf(result.cost))
        self.assertEqual(simulate_dynamic(gmap)[-1].status, "no_path")

    def test_start_is_goal(self):
        gmap = generate_map(1, 1, wall_density=1, seed=2)
        result = dijkstra(gmap)
        self.assertEqual(result.path, [(0, 0)])
        self.assertEqual(result.cost, 0)
        self.assertEqual(simulate_dynamic(gmap)[-1].status, "reached")

    def test_generation_is_repeatable(self):
        a = generate_map(seed=42)
        b = generate_map(seed=42)
        np.testing.assert_array_equal(a.weights, b.weights)
        self.assertEqual((a.start, a.goal), (b.start, b.goal))
        self.assertTrue(a.passable(*a.start))
        self.assertTrue(a.passable(*a.goal))

    def test_valid_paths_and_admissible_heuristics(self):
        for seed in range(10):
            gmap = generate_map(22, 16, seed=seed, start=(0, 0), goal=(21, 15))
            for eight in (False, True):
                baseline = dijkstra(gmap, eight)
                for heuristic in (h_manhattan, h_euclidean, h_chebyshev):
                    with self.subTest(seed=seed, eight=eight, heuristic=heuristic.__name__):
                        result = astar(gmap, heuristic, eight)
                        self.assertEqual(baseline.found, result.found)
                        if not result.found:
                            continue
                        self.assertEqual((result.path[0], result.path[-1]), (gmap.start, gmap.goal))
                        cost = 0.0
                        for first, second in zip(result.path, result.path[1:]):
                            self.assertTrue(gmap.passable(*second))
                            step = math.dist(first, second)
                            allowed = (1, math.sqrt(2)) if eight else (1,)
                            self.assertIn(step, allowed)
                            cost += gmap.cost(*second) * step
                        self.assertAlmostEqual(result.cost, cost)
                        if not (eight and heuristic is h_manhattan):
                            self.assertAlmostEqual(result.cost, baseline.cost)

    def test_manhattan_overestimates_diagonal(self):
        gmap = GridMap(2, 2, np.ones((2, 2)), (0, 0), (1, 1))
        self.assertGreater(h_manhattan(gmap.start, gmap.goal), dijkstra(gmap, True).cost)


class DynamicTests(unittest.TestCase):
    def test_replan_from_current_cell(self):
        gmap = GridMap(5, 3, np.ones((3, 5)), (0, 1), (4, 1))
        frames = simulate_dynamic(gmap, obstacle_schedule={1: (2, 1), 2: (0, 0)},
                                  n_obstacles=1)
        event = next(frame for frame in frames if frame.added_wall)
        self.assertEqual(event.position, (1, 1))
        self.assertEqual(event.path[0], event.position)
        self.assertNotIn((2, 1), event.path)
        self.assertEqual(frames[-1].replans, 1)
        self.assertEqual(frames[-1].walls, ((2, 1),))
        self.assertEqual(frames[-1].status, "reached")
        self.assertEqual(frames[-1].cost, 6)
        self.assertTrue(np.all(gmap.weights == 1))

    def test_replan_can_fail(self):
        gmap = GridMap(4, 1, np.ones((1, 4)), (0, 0), (3, 0))
        frames = simulate_dynamic(gmap, obstacle_schedule={1: (2, 0)})
        self.assertEqual(frames[-1].position, (1, 0))
        self.assertEqual(frames[-1].status, "no_path")
        self.assertEqual(frames[-1].replans, 1)

