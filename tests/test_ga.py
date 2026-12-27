# encoding=utf8
import numpy as np

from niapy.algorithms.algorithm import Individual
from niapy.algorithms.basic import GeneticAlgorithm
from niapy.algorithms.basic.ga import two_point_crossover, multi_point_crossover, creep_mutation, roulette_selection, \
    crossover_uros, mutation_uros, uniform_crossover
from niapy.problems import Sphere
from niapy.task import Task
from tests.test_algorithm import AlgorithmTestCase, MyProblem


class GATestCase(AlgorithmTestCase):
    def setUp(self):
        AlgorithmTestCase.setUp(self)
        self.algo = GeneticAlgorithm

    def test_custom(self):
        ga_custom = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, seed=self.seed)
        ga_customc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_custom, ga_customc, MyProblem())

    def test_griewank(self):
        ga_griewank = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, seed=self.seed)
        ga_griewankc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_griewank, ga_griewankc)

    def test_two_point_crossover_fine_c(self):
        ga_tpcr = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=two_point_crossover, seed=self.seed)
        ga_tpcrc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=two_point_crossover, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_tpcr, ga_tpcrc, MyProblem())

    def test_two_point_crossover(self):
        ga_tpcr = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=two_point_crossover, seed=self.seed)
        ga_tpcrc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=two_point_crossover, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_tpcr, ga_tpcrc)

    def test_multi_point_crossover_fine_c(self):
        ga_mpcr = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=4, crossover=multi_point_crossover, seed=self.seed)
        ga_mpcrc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=4, crossover=multi_point_crossover, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_mpcr, ga_mpcrc, MyProblem())

    def test_multi_point_crossover(self):
        ga_mpcr = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=4, crossover=multi_point_crossover, seed=self.seed)
        ga_mpcrc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=4, crossover=multi_point_crossover, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_mpcr, ga_mpcrc)

    def test_creep_mutation_fine_c(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=creep_mutation, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=creep_mutation, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc, MyProblem())

    def test_creep_mutation(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=creep_mutation, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=creep_mutation, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc)

    def test_roulette_selection_c(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, selection=roulette_selection, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, selection=roulette_selection, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc, MyProblem())

    def test_roulette_selection(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, selection=roulette_selection, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, selection=roulette_selection, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc)

    def test_crossover_uros_c(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=crossover_uros, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=crossover_uros, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc, MyProblem())

    def test_crossover_uros(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=crossover_uros, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, crossover=crossover_uros, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc)

    def test_mutation_uros_c(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=mutation_uros, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=mutation_uros, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc, MyProblem())

    def test_mutation_uros(self):
        ga_crmt = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=mutation_uros, seed=self.seed)
        ga_crmtc = self.algo(population_size=10, tournament_size=4, mutation_rate=0.05, crossover_rate=0.4, mutation=mutation_uros, seed=self.seed)
        AlgorithmTestCase.test_algorithm_run(self, ga_crmt, ga_crmtc)

    def test_crossover_combines_two_parents(self):
        rates = {uniform_crossover: 0.5, two_point_crossover: 0.5, multi_point_crossover: 2, crossover_uros: 0.5}
        for crossover, rate in rates.items():
            with self.subTest(crossover=crossover.__name__):
                rng = np.random.default_rng(self.seed)
                pop = [Individual(x=np.full(10, float(i)), e=False) for i in range(4)]
                offspring = [crossover(pop, 0, rate, rng) for _ in range(50)]
                self.assertTrue(np.any(offspring))
                for i, ind in enumerate(pop):
                    np.testing.assert_array_equal(ind.x, np.full(10, float(i)))

    def test_offspring_come_from_selected_parents(self):
        def select_best(pop, _ic, _ts, _x_b, _rng):
            return min(pop, key=lambda ind: ind.f)

        def no_mutation(pop, ic, _mr, _task, _rng):
            return pop[ic].x

        task = Task(problem=Sphere(dimension=5), max_iters=10)
        ga = self.algo(population_size=10, selection=select_best, mutation=no_mutation, seed=self.seed)
        pop, fpop, params = ga.init_population(task)
        best = pop[np.argmin(fpop)].x.copy()
        new_pop, _, _, _, _ = ga.run_iteration(task, pop, fpop, best, np.min(fpop), **params)
        for ind in new_pop:
            np.testing.assert_array_equal(ind.x, best)
