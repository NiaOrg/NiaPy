# encoding=utf8
import numpy as np

from niapy.algorithms.basic import GreyWolfOptimizer
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class GWOTestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GreyWolfOptimizer

    def test_custom(self):
        gwo_custom = self.algo(population_size=10, seed=self.seed)
        gwo_customc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gwo_custom, gwo_customc, MyProblem())

    def test_griewank(self):
        gwo_griewank = self.algo(population_size=10, seed=self.seed)
        gwo_griewankc = self.algo(population_size=10, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, gwo_griewank, gwo_griewankc)

    def test_decay_with_iteration_budget(self):
        def init(task, **kwargs):
            pop = np.arange(3.0).reshape(3, 1)
            return pop, np.apply_along_axis(task.eval, 1, pop)

        gwo = self.algo(population_size=3, initialization_function=init)
        gwo.random = np.zeros
        task = Task(problem=MyProblem(1), max_iters=4)
        pop, fitness, params = gwo.init_population(task)
        # With zero draws the wolf at 1 moves to the leaders' mean plus a.
        for expected in (3.0, 2.5, 2.0, 1.5):
            moved, *_ = gwo.run_iteration(
                task, pop.copy(), fitness.copy(), pop[0], fitness[0], **params
            )
            self.assertEqual(moved[1, 0], expected)
            task.next_iter()
