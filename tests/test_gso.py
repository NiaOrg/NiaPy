# encoding=utf8
import numpy as np

from niapy.algorithms.basic import GlowwormSwarmOptimization, GlowwormSwarmOptimizationV1, GlowwormSwarmOptimizationV2, \
    GlowwormSwarmOptimizationV3
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class GSOTestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GlowwormSwarmOptimization

    def test_custom(self):
        gso_custom = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        gso_customc = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_custom, gso_customc, MyProblem())

    def test_griewank(self):
        gso_griewank = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        gso_griewankc = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_griewank, gso_griewankc)

    def test_move_select(self):
        algo = self.algo(population_size=4, seed=self.seed)
        # glowworms 1 and 3 are the only neighbors of glowworm 0
        pb = np.array([0.0, 0.25, 0.0, 0.75])
        moves = np.bincount([algo.move_select(pb, 0) for _ in range(2000)], minlength=4)
        self.assertEqual(moves[0] + moves[2], 0)
        self.assertAlmostEqual(moves[3] / 2000, 0.75, delta=0.05)
        # without neighbors a glowworm stays where it is
        self.assertEqual({algo.move_select(np.zeros(4), 2) for _ in range(20)}, {2})


class GSOv1TestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GlowwormSwarmOptimizationV1

    def test_custom(self):
        gso_custom = self.algo(population_size=10, seed=self.seed)
        gso_customc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_custom, gso_customc, MyProblem())

    def test_griewank(self):
        gso_griewank = self.algo(population_size=10, seed=self.seed)
        gso_griewankc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_griewank, gso_griewankc)


class GSOv2TestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GlowwormSwarmOptimizationV2

    def test_custom(self):
        gso_custom = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        gso_customc = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_custom, gso_customc, MyProblem())

    def test_griewank(self):
        gso_griewank = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        gso_griewankc = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_griewank, gso_griewankc)


class GSOv3TestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GlowwormSwarmOptimizationV3

    def test_custom(self):
        gso_custom = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        gso_customc = self.algo(population_size=10, a=7, Rmin=0.1, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_custom, gso_customc, MyProblem())

    def test_griewank(self):
        gso_griewank = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        gso_griewankc = self.algo(population_size=10, a=5, Rmin=0.01, Rmax=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gso_griewank, gso_griewankc)

    def test_range_update(self):
        algo = self.algo(population_size=10, nt=3, beta=0.1, beta1=0.2, seed=self.seed)
        self.assertAlmostEqual(algo.range_update(5.0, np.array([1, 0, 1, 0]), 10.0), 5.2)
        self.assertAlmostEqual(algo.range_update(5.0, np.array([1, 1, 1, 1]), 10.0), 4.2)
