# encoding=utf8
import threading
from unittest import TestCase

import numpy as np
from numpy.random import SeedSequence, default_rng

from niapy.algorithms.algorithm import Algorithm
from niapy.task import Task
from niapy.runner import Runner
from niapy.util.factory import get_algorithm


class FailingAlgorithm(Algorithm):
    r"""Algorithm that always fails in the iteration step, for testing failure handling."""

    def __init__(self, **kwargs):
        r"""Initialize the failing test algorithm with a small default population."""
        kwargs.setdefault('population_size', 10)
        super().__init__(**kwargs)

    def run_iteration(self, task, pop, fpop, xb, fxb, **params):
        raise ValueError('boom')


class AlgorithmFailureTestCase(TestCase):
    def test_main_thread_reraises(self):
        task = Task(dimension=2, problem='sphere', max_evals=100)
        self.assertRaises(ValueError, FailingAlgorithm().run, task)

    def test_main_thread_interrupt_not_swallowed(self):
        class Interrupting(Algorithm):
            def run_iteration(self, task, pop, fpop, xb, fxb, **params):
                raise KeyboardInterrupt()
        task = Task(dimension=2, problem='sphere', max_evals=100)
        self.assertRaises(KeyboardInterrupt, Interrupting().run, task)

    def test_worker_thread_stores_exception(self):
        task = Task(dimension=2, problem='sphere', max_evals=100)
        algo = FailingAlgorithm()
        outcome = []
        worker = threading.Thread(target=lambda: outcome.append(algo.run(task)))
        worker.start()
        worker.join()
        self.assertEqual(len(outcome), 1)
        self.assertIsNone(outcome[0][0])
        self.assertIsNone(outcome[0][1])
        self.assertTrue(algo.bad_run())
        self.assertIsInstance(algo.exception, ValueError)


class RunnerIsolationTestCase(TestCase):
    def test_runner_surfaces_failure(self):
        runner = Runner(2, 50, 1, [FailingAlgorithm()], ['sphere'])
        self.assertRaises(ValueError, runner.run)

    def test_template_not_reused_and_reproducible(self):
        template = get_algorithm('DifferentialEvolution', population_size=10, seed=123)
        first = Runner(2, 50, 2, [template], ['sphere']).run()
        self.assertIsNone(template.exception)
        self.assertEqual(template.seed, 123)
        cell = first['DifferentialEvolution']['sphere']
        self.assertEqual(len(cell), 2)
        self.assertTrue(all(entry[0] is not None for entry in cell))
        rerun = Runner(2, 50, 2, [get_algorithm('DifferentialEvolution', population_size=10, seed=123)], ['sphere']).run()
        rerun_cell = rerun['DifferentialEvolution']['sphere']
        for (xb1, f1), (xb2, f2) in zip(cell, rerun_cell):
            self.assertTrue(np.array_equal(xb1, xb2))
            self.assertAlmostEqual(f1, f2)

    def test_bad_export_keeps_type_error(self):
        runner = Runner(2, 10, 1, ['GreyWolfOptimizer'], ['sphere'])
        with self.assertRaises(TypeError) as ctx:
            runner.run(export='pandas')
        self.assertIn('pandas', str(ctx.exception))
        self.assertIn('dataframe', str(ctx.exception))


class RunnerSeedKindsTestCase(TestCase):
    def _run_cell(self, seed):
        template = get_algorithm('DifferentialEvolution', population_size=10, seed=seed)
        results = Runner(2, 50, 2, [template], ['sphere']).run()
        cell = results['DifferentialEvolution']['sphere']
        self.assertEqual(len(cell), 2)
        self.assertTrue(all(entry[0] is not None for entry in cell))
        return cell

    def _assert_cells_equal(self, first, second):
        for (xb1, f1), (xb2, f2) in zip(first, second):
            self.assertTrue(np.array_equal(xb1, xb2))
            self.assertAlmostEqual(f1, f2)

    def test_generator_seed_runs(self):
        self._run_cell(default_rng(123))

    def test_seed_sequence_seed_runs(self):
        self._run_cell(SeedSequence(123))

    def test_int_and_none_seeds_run(self):
        self._run_cell(123)
        self._run_cell(None)

    def test_generator_seed_reproducible(self):
        self._assert_cells_equal(self._run_cell(default_rng(123)), self._run_cell(default_rng(123)))

    def test_seed_sequence_seed_reproducible(self):
        self._assert_cells_equal(self._run_cell(SeedSequence(123)), self._run_cell(SeedSequence(123)))

    def test_template_generator_not_mutated(self):
        user_rng = default_rng(123)
        before = user_rng.bit_generator.state
        template = get_algorithm('DifferentialEvolution', population_size=10, seed=user_rng)
        Runner(2, 50, 2, [template], ['sphere']).run()
        self.assertEqual(user_rng.bit_generator.state, before)
