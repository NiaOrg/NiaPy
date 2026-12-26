# encoding=utf8
import numpy as np

from niapy.algorithms.basic import SineCosineAlgorithm
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class SCATestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = SineCosineAlgorithm

    def test_algorithm_info(self):
        self.assertIsNotNone(self.algo.info())

    def test_custom(self):
        sca_custom = self.algo(population_size=35, a=7, r_min=0.1, r_max=3, seed=self.seed)
        sca_customc = self.algo(population_size=35, a=7, r_min=0.1, r_max=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, sca_custom, sca_customc, MyProblem())

    def test_griewank(self):
        sca_griewank = self.algo(population_size=10, a=5, r_min=0.01, r_max=3, seed=self.seed)
        sca_griewankc = self.algo(population_size=10, a=5, r_min=0.01, r_max=3, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, sca_griewank, sca_griewankc)

    def test_population_moves(self):
        sca = self.algo(population_size=10, seed=self.seed)
        task = Task(problem=MyProblem(), max_iters=50)
        population, fitness, _ = sca.init_population(task)
        best_x, best_fitness = sca.get_best(population, fitness)
        new_population, _, _, _, _ = sca.run_iteration(task, population.copy(), fitness, best_x, best_fitness)
        self.assertFalse(np.array_equal(population, new_population))

    def test_max_evals_matches_max_iters(self):
        # 500 evaluations: the initial population and 49 iterations
        fitness = []
        for kwargs in ({'max_evals': 500}, {'max_evals': 500, 'max_iters': 50}):
            sca = self.algo(population_size=10, seed=self.seed)
            fitness.append(sca.run(Task(problem=MyProblem(), **kwargs))[1])
        self.assertEqual(fitness[0], fitness[1])
