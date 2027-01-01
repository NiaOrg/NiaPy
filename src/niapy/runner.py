# encoding=utf8

"""Implementation of Runner utility class."""

import copy
import datetime
import logging
import os

import numpy as np
import pandas as pd
from numpy.random import Generator, SeedSequence, default_rng

from niapy.algorithms.algorithm import Algorithm
from niapy.task import Task
from niapy.util.factory import get_algorithm
from niapy.util.statistics import extract_fitness_table, friedman_test, pairwise_wilcoxon_test

logging.basicConfig()
logger = logging.getLogger('niapy.runner.Runner')
logger.setLevel('INFO')

__all__ = ["Runner"]


def _derive_run_rng(base_seed, seed_rng, problem_index, run_index):
    r"""
    Create the random generator for one benchmark repeat.

    Args:
        base_seed: Seed stored on the algorithm template. May be `None`, an integer,
            a sequence of integers, a `numpy.random.SeedSequence` or a `numpy.random.Generator`.
        seed_rng (Optional[numpy.random.Generator]): Private copy of the template generator,
            used only to draw seed material when `base_seed` is a `Generator`.
        problem_index (int): Index of the problem within this run.
        run_index (int): Index of the repeat within the problem.

    Returns
    -------
        numpy.random.Generator: Generator dedicated to a single repeat.

    """
    if base_seed is None:
        return default_rng()
    if isinstance(base_seed, SeedSequence):
        return default_rng(SeedSequence(
            base_seed.entropy,
            spawn_key=base_seed.spawn_key + (problem_index, run_index),
            pool_size=base_seed.pool_size,
        ))
    if isinstance(base_seed, Generator):
        if not isinstance(seed_rng, Generator):
            seed_rng = default_rng()
        ints = seed_rng.integers(0, 2 ** 32, size=4)
        return default_rng(SeedSequence([*ints, problem_index, run_index]).generate_state(1)[0])
    if isinstance(base_seed, (int, np.integer)):
        child_seed = SeedSequence([int(base_seed), problem_index, run_index]).generate_state(1)[0]
        return default_rng(child_seed)
    child_seed = SeedSequence([*base_seed, problem_index, run_index]).generate_state(1)[0]
    return default_rng(child_seed)


class Runner:
    r"""Runner utility feature.

    Feature which enables running multiple algorithms with multiple problems.
    It also support exporting results in various formats (e.g. Pandas DataFrame, JSON, Excel)

    Attributes:
        dimension (int): Dimension of problem
        max_evals (int): Number of function evaluations
        runs (int): Number of repetitions
        algorithms (Union[List[str], List[Algorithm]]): List of algorithms to run
        problems (List[Union[str, Problem]]): List of problems to run

    """

    def __init__(self, dimension=10, max_evals=1000000, runs=1, algorithms='ArtificialBeeColonyAlgorithm',
                 problems='Ackley'):
        r"""Initialize Runner.

        Args:
            dimension (int): Dimension of problem
            max_evals (int): Number of function evaluations
            runs (int): Number of repetitions
            algorithms (List[Algorithm]): List of algorithms to run
            problems (List[Union[str, Problem]]): List of problems to run

        """
        self.dimension = dimension
        self.max_evals = max_evals
        self.runs = runs
        self.algorithms = algorithms
        self.problems = problems
        self.results = {}

    def task_factory(self, name):
        r"""Create optimization task.

        Args:
            name (str): Problem name.

        Returns:
            Task: Optimization task to use.

        """
        return Task(max_evals=self.max_evals, dimension=self.dimension, problem=name)

    @classmethod
    def __create_export_dir(cls):
        if not os.path.exists("export"):
            os.makedirs("export")

    @classmethod
    def __generate_export_name(cls, extension):
        Runner.__create_export_dir()
        return "export/" + str(datetime.datetime.now()).replace(":", ".") + "." + extension

    def __export_to_dataframe_pickle(self):
        dataframe = pd.DataFrame.from_dict(self.results)
        dataframe.to_pickle(self.__generate_export_name("pkl"))
        logger.info("Export to Pandas DataFrame pickle (pkl) completed!")

    def __export_to_json(self):
        dataframe = pd.DataFrame.from_dict(self.results)
        dataframe.to_json(self.__generate_export_name("json"))
        logger.info("Export to JSON file completed!")

    def __export_to_xlsx(self):
        dataframe = pd.DataFrame.from_dict(self.results)
        dataframe.to_excel(self.__generate_export_name("xlsx"))
        logger.info("Export to XLSX file completed!")

    def run(self, export="dataframe", verbose=False):
        """Execute runner.

        Args:
            export (str): Takes export type (e.g. dataframe, json, excel) (default: "dataframe")
            verbose (bool): Switch for verbose logging (default: {False})

        Returns:
            dict: Returns dictionary of results

        Raises:
            TypeError: Raises TypeError if export type is not supported

        """
        for alg in self.algorithms:
            if not isinstance(alg, "".__class__):
                alg_name = str(type(alg).__name__)
            else:
                alg_name = alg

            self.results[alg_name] = {}

            if verbose:
                logger.info("Running %s...", alg_name)

            for problem_index, problem in enumerate(self.problems):
                if not isinstance(problem, "".__class__):
                    problem_name = str(type(problem).__name__)
                else:
                    problem_name = problem

                if verbose:
                    logger.info("Running %s algorithm on %s problem...", alg_name, problem_name)

                self.results[alg_name][problem_name] = []
                for run_index in range(self.runs):
                    if isinstance(alg, Algorithm):
                        algorithm = copy.deepcopy(alg, {id(alg.exception): None})
                        algorithm.exception = None
                        algorithm.callbacks.set_algorithm(algorithm)
                        base_seed = getattr(alg, 'seed', None)
                        seed_rng = algorithm.rng
                    else:
                        algorithm = get_algorithm(alg)
                        base_seed = getattr(algorithm, 'seed', None)
                        seed_rng = None
                    algorithm.rng = _derive_run_rng(base_seed, seed_rng, problem_index, run_index)
                    task = self.task_factory(problem)
                    result = algorithm.run(task)
                    if algorithm.bad_run():
                        raise algorithm.exception
                    self.results[alg_name][problem_name].append(result)
            if verbose:
                logger.info("---------------------------------------------------")
        if export == "dataframe":
            self.__export_to_dataframe_pickle()
        elif export == "json":
            self.__export_to_json()
        elif export == "excel":
            self.__export_to_xlsx()
        else:
            raise TypeError('Passed export type %s is not supported! Supported types are: dataframe, json, excel.' % export)
        return self.results

    def evaluate_statistics(
        self,
        external_results=None,
        aggregate="mean",
        minimize=True,
        alternative="two-sided",
        zero_method="wilcox",
        correction=False,
        method="auto",
        p_adjust="holm",
    ):
        """Statistically evaluate benchmark results with Friedman and Wilcoxon tests.

        Optionally merges results from external/custom algorithms outside NiaPy
        before computing the fitness summary table, Friedman rank-sum test
        (when at least 3 algorithms are compared), and pairwise Wilcoxon
        signed-rank tests.

        Args:
            external_results (Optional[Union[dict, pandas.DataFrame]]): External
                algorithm results in any format accepted by
                :func:`niapy.util.statistics.extract_fitness_table`.
            aggregate (Optional[str]): Aggregation over repeated runs per problem
                (``'mean'``, ``'median'``, ``'min'``, ``'max'``, or ``None``).
            minimize (bool): Whether smaller fitness values are better (default: ``True``).
            alternative (str): Alternative hypothesis for Wilcoxon tests.
            zero_method (str): Zero-difference handling for Wilcoxon tests.
            correction (bool): Continuity correction for Wilcoxon normal approximation.
            method (str): P-value computation method for Wilcoxon tests.
            p_adjust (Optional[str]): Multiple-comparison adjustment for pairwise Wilcoxon
                tests (``'holm'``, ``'bonferroni'``, or ``None``).

        Returns:
            dict: Dictionary with keys:
                * ``'table'`` (:class:`pandas.DataFrame`): Normalized fitness table.
                * ``'friedman'`` (:class:`~niapy.util.statistics.FriedmanResult` or ``None``):
                  Friedman test result when ``>= 3`` algorithms and ``>= 2`` observations
                  are available, otherwise ``None``.
                * ``'wilcoxon'`` (:class:`pandas.DataFrame`): Pairwise Wilcoxon test table.

        Raises:
            RuntimeError: If called before :meth:`run` has populated ``self.results``.
            ValueError: If fewer than 2 algorithms are available or inputs are incompatible.

        """
        if not self.results:
            raise RuntimeError("No results available. Call `run()` before evaluating statistics.")

        table = extract_fitness_table(
            self.results,
            external_results=external_results,
            aggregate=aggregate,
        )
        friedman = (
            friedman_test(table, minimize=minimize)
            if table.shape[1] >= 3 and table.shape[0] >= 2
            else None
        )
        wilcoxon = pairwise_wilcoxon_test(
            table,
            alternative=alternative,
            zero_method=zero_method,
            correction=correction,
            method=method,
            p_adjust=p_adjust,
        )
        return {"table": table, "friedman": friedman, "wilcoxon": wilcoxon}
