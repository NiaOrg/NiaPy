import numpy as np

from niapy.algorithms.basic import MonarchButterflyOptimization
from niapy.problems import Sphere
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class MBOTestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = MonarchButterflyOptimization

    def test(self):
        mbo = self.algo(population_size=10, PAR=5.0 / 12.0, PER=1.2, seed=self.seed)
        mboc = self.algo(population_size=10, PAR=5.0 / 12.0, PER=1.2, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, mbo, mboc, MyProblem())

    def test_griewank(self):
        mbo_griewank = self.algo(population_size=10, PAR=5.0 / 12.0, PER=1.2, seed=self.seed)
        mbo_griewankc = self.algo(population_size=10, PAR=5.0 / 12.0, PER=1.2, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, mbo_griewank, mbo_griewankc)

    def test_adjusting_operator_keeps_dimensions(self):
        mbo = self.algo(population_size=10, seed=self.seed)
        mbo.bar = 1.0  # no random step
        dimensions = np.arange(5.0)
        butterflies = np.tile(dimensions, (10, 1))
        butterflies = mbo.adjusting_operator(0, 10, 5, mbo.np1, mbo.np2, butterflies, dimensions)
        np.testing.assert_array_equal(butterflies, np.tile(dimensions, (10, 1)))

    def test_one_dimension(self):
        x, fitness = self.algo(population_size=10, seed=self.seed).run(Task(problem=Sphere(1), max_iters=5))
        self.assertAlmostEqual(fitness, x[0]**2)

    def test_evaluates_each_butterfly_once(self):
        task = Task(problem=Sphere(5), max_iters=5)
        self.algo(population_size=10, seed=self.seed).run(task)
        self.assertEqual(task.evals, 10 + 5 * 10)
