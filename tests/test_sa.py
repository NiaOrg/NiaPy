# encoding=utf8
import numpy as np

from niapy.algorithms.other import SimulatedAnnealing
from niapy.algorithms.other.sa import cool_linear
from niapy.problems import Sphere
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class SATestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = SimulatedAnnealing

    def test_custom(self):
        ca_custom = self.algo(population_size=10, seed=self.seed)
        ca_customc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ca_custom, ca_customc, MyProblem())

    def test_griewank(self):
        ca_griewank = self.algo(population_size=10, seed=self.seed)
        ca_griewankc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ca_griewank, ca_griewankc)

    def test_custom1(self):
        ca_custom = self.algo(population_size=10, seed=self.seed, cooling_method=cool_linear)
        ca_customc = self.algo(population_size=10, seed=self.seed, cooling_method=cool_linear)
        AlgorithmTestCase.test_algorithm_run(self, ca_custom, ca_customc, MyProblem())

    def test_griewank1(self):
        ca_griewank = self.algo(population_size=10, seed=self.seed, cooling_method=cool_linear)
        ca_griewankc = self.algo(population_size=10, seed=self.seed, cooling_method=cool_linear)
        AlgorithmTestCase.test_algorithm_run(self, ca_griewank, ca_griewankc)

    def acceptance_rate(self, x_fit, temperature, n=5000):
        # delta=0 proposes x again, so the fitness always changes from x_fit to 1
        algorithm = self.algo(delta=0, seed=self.seed)
        task = Task(Sphere(dimension=1))
        x = np.ones(1)
        accepted = 0
        for _ in range(n):
            new_x, *_ = algorithm.run_iteration(task, x, x_fit, x, x_fit, current_temperature=temperature)
            accepted += new_x is not x
        return accepted / n

    def test_acceptance_probability(self):
        for temperature in (0.5, 1, 4):
            self.assertAlmostEqual(self.acceptance_rate(0.0, temperature), np.exp(-1 / temperature), delta=0.03)
        self.assertEqual(self.acceptance_rate(2.0, 1), 1)

    def test_only_improvements_without_temperature(self):
        for temperature in (0, -1):
            self.assertEqual(self.acceptance_rate(0.0, temperature), 0)
            self.assertEqual(self.acceptance_rate(2.0, temperature), 1)
