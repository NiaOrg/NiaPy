# encoding=utf8
import numpy as np

from niapy.algorithms.other import NelderMeadMethod
from niapy.problems import Sphere
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class NMMTestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = NelderMeadMethod

    def test_custom(self):
        nmm_custom = self.algo(population_size=10, C_a=2, C_r=0.5, seed=self.seed)
        nmm_customc = self.algo(population_size=10, C_a=2, C_r=0.5, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, nmm_custom, nmm_customc, MyProblem())

    def test_griewank(self):
        nmm_griewank = self.algo(population_size=10, C_a=5, C_r=0.5, seed=self.seed)
        nmm_griewankc = self.algo(population_size=10, C_a=5, C_r=0.5, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, nmm_griewank, nmm_griewankc)

    def test_michalewicz(self):
        nmm_griewank = self.algo(population_size=10, C_a=5, C_r=0.5, seed=self.seed)
        nmm_griewankc = self.algo(population_size=10, C_a=5, C_r=0.5, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, nmm_griewank, nmm_griewankc, 'michalewicz', max_iters=10000000)

    def test_reflection_between_best_and_second_worst(self):
        task = Task(problem=Sphere(dimension=2, lower=-10, upper=10), max_evals=100)
        population = np.array([[0.1, 0.0], [0.0, 2.0], [3.0, 3.0]])
        fitness = np.array([0.01, 4.0, 18.0])
        # the reflected point is worse than the best one but better than the
        # second worst, so it replaces the worst point
        population, fitness = self.algo(seed=self.seed).method(population, fitness, task)
        np.testing.assert_allclose(population[-1], [-0.245, 0.8])
        self.assertAlmostEqual(fitness[-1], 0.700025)
        self.assertEqual(task.evals, 1)

    def test_expansion_when_reflection_is_the_new_best(self):
        task = Task(problem=Sphere(dimension=2, lower=-10, upper=10), max_evals=100)
        population = np.array([[1.0, 0.0], [0.0, 1.5], [3.0, 3.0]])
        fitness = np.array([1.0, 2.25, 18.0])
        # the reflected point (0.25, 0.525) is better than the best one, so the
        # expanded point (-0.25, 0.075) is tried and kept, as it is even better
        population, fitness = self.algo(seed=self.seed).method(population, fitness, task)
        np.testing.assert_allclose(population[-1], [-0.25, 0.075])
        self.assertAlmostEqual(fitness[-1], 0.068125)
        self.assertEqual(task.evals, 2)
