"""Statistical evaluation utilities for comparing optimization algorithm results."""

import math
from dataclasses import dataclass
from itertools import combinations
from numbers import Real

import numpy as np
import pandas as pd

__all__ = [
    'FriedmanResult',
    'WilcoxonResult',
    'extract_fitness_table',
    'friedman_test',
    'pairwise_wilcoxon_test',
    'wilcoxon_test',
]

_AGGREGATORS = {
    'mean': np.mean,
    'median': np.median,
    'min': np.min,
    'max': np.max,
}
_ALTERNATIVES = ('two-sided', 'less', 'greater')
_ZERO_METHODS = ('wilcox', 'pratt')
_WILCOXON_METHODS = ('auto', 'exact', 'approx')
_P_ADJUST_METHODS = (None, 'holm', 'bonferroni')


@dataclass(frozen=True)
class FriedmanResult:
    """Result of the Friedman rank-sum test.

    Attributes:
        statistic (float): Tie-corrected Friedman chi-square test statistic.
        pvalue (float): Associated p-value from the chi-square distribution with ``df`` degrees of freedom.
        average_ranks (dict[str, float]): Mean rank of each algorithm across blocks (lower is better).
        df (int): Degrees of freedom (``k - 1`` where ``k`` is the number of algorithms).

    """

    statistic: float
    pvalue: float
    average_ranks: dict[str, float]
    df: int


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of the Wilcoxon signed-rank test.

    Attributes:
        statistic (float): Sum of positive ranks for one-sided tests, or ``min(R+, R-)`` for two-sided tests.
        pvalue (float): Associated p-value for the selected ``alternative``.
        alternative (str): Alternative hypothesis (``'two-sided'``, ``'less'``, or ``'greater'``).
        n_nonzero (int): Number of non-zero paired differences.

    """

    statistic: float
    pvalue: float
    alternative: str
    n_nonzero: int


def _is_real_scalar(value):
    return isinstance(value, (Real, np.number)) and not isinstance(value, (bool, np.bool_))


def _is_solution_fitness_pair(item):
    return (
        isinstance(item, (tuple, list))
        and len(item) == 2
        and isinstance(item[0], (np.ndarray, list, tuple))
        and _is_real_scalar(item[1])
    )


def _extract_cell_fitness_values(cell):
    """Extract a 1D list of finite float fitness values from a result cell."""
    if _is_real_scalar(cell):
        val = float(cell)
        if not math.isfinite(val):
            raise ValueError('Fitness values must be finite numbers.')
        return [val]

    if _is_solution_fitness_pair(cell):
        val = float(cell[1])
        if not math.isfinite(val):
            raise ValueError('Fitness values must be finite numbers.')
        return [val]

    if isinstance(cell, (list, tuple, np.ndarray)):
        items = list(cell)
        if not items:
            raise ValueError('Result entries must not be empty.')
        values = []
        for item in items:
            if _is_solution_fitness_pair(item):
                val = float(item[1])
            elif _is_real_scalar(item):
                val = float(item)
            else:
                raise ValueError(f'Unsupported result entry: {item!r}.')
            if not math.isfinite(val):
                raise ValueError('Fitness values must be finite numbers.')
            values.append(val)
        return values

    raise ValueError(f'Unsupported result value: {cell!r}.')


def _normalize_single_source(results, aggregate):
    """Convert a single result mapping or DataFrame into a numeric fitness DataFrame."""
    if isinstance(results, pd.DataFrame):
        if results.empty:
            raise ValueError('Results DataFrame must not be empty.')
        if not results.index.is_unique or not results.columns.is_unique:
            raise ValueError('Results DataFrame index and columns must be unique.')
        raw_columns = {
            str(col): {idx: results.at[idx, col] for idx in results.index}
            for col in results.columns
        }
        row_order = list(results.index)
    elif isinstance(results, dict):
        if not results:
            raise ValueError('Results dictionary must not be empty.')
        first_val = next(iter(results.values()))
        if isinstance(first_val, dict):
            row_order = None
            raw_columns = {}
            for alg, prob_map in results.items():
                if not isinstance(prob_map, dict) or not prob_map:
                    raise ValueError(f'Algorithm {alg!r} must map to a non-empty dict of problem results.')
                keys = list(prob_map.keys())
                if row_order is None:
                    row_order = keys
                elif set(keys) != set(row_order):
                    raise ValueError(
                        f'Problem mismatch for algorithm {alg!r}: expected {set(row_order)}, got {set(keys)}.'
                    )
                raw_columns[str(alg)] = prob_map
        else:
            lengths = set()
            flat_data = {}
            for alg, seq in results.items():
                vals = _extract_cell_fitness_values(seq)
                lengths.add(len(vals))
                flat_data[str(alg)] = vals
            if len(lengths) != 1:
                raise ValueError('All algorithms must have the same number of observations.')
            return pd.DataFrame(flat_data, dtype=float)
    else:
        raise TypeError('Results must be a dict or pandas.DataFrame.')

    if aggregate is not None:
        agg_fn = _AGGREGATORS[aggregate]
        table = {}
        for alg, prob_map in raw_columns.items():
            table[alg] = [float(agg_fn(_extract_cell_fitness_values(prob_map[row]))) for row in row_order]
        return pd.DataFrame(table, index=row_order, dtype=float)

    expanded_index = []
    expanded_cols = {alg: [] for alg in raw_columns}
    for row in row_order:
        per_alg_runs = {alg: _extract_cell_fitness_values(prob_map[row]) for alg, prob_map in raw_columns.items()}
        run_counts = {len(runs) for runs in per_alg_runs.values()}
        if len(run_counts) != 1:
            raise ValueError(
                f'All algorithms must have the same number of runs for problem {row!r} when aggregate=None.'
            )
        n_runs = next(iter(run_counts))
        for run_idx in range(n_runs):
            expanded_index.append(row if n_runs == 1 else f'{row}[{run_idx}]')
        for alg, runs in per_alg_runs.items():
            expanded_cols[alg].extend(runs)
    return pd.DataFrame(expanded_cols, index=expanded_index, dtype=float)


def extract_fitness_table(results, external_results=None, aggregate='mean'):
    """Extract a clean numeric fitness table from NiaPy and optional external results.

    Supports:
        * ``Runner.results`` dictionaries mapping ``{algorithm: {problem: [(x, fitness), ...]}}``
        * Nested dictionaries mapping ``{algorithm: {problem: [fitness, ...]}}`` or ``{algorithm: {problem: fitness}}``
        * Flat dictionaries mapping ``{algorithm: [fitness, ...]}``
        * ``pandas.DataFrame`` objects (rows as problems/blocks, columns as algorithms),
          including DataFrames loaded from ``Runner`` pickle or JSON exports.

    Args:
        results (Union[dict, pandas.DataFrame]): Primary benchmark results.
        external_results (Optional[Union[dict, pandas.DataFrame]]): Optional external/custom
            algorithm results in any supported format to merge alongside ``results``.
        aggregate (Optional[str]): Aggregation over repeated runs per problem. One of
            ``'mean'``, ``'median'``, ``'min'``, ``'max'``, or ``None`` (keep each paired run
            as a separate observation row).

    Returns:
        pandas.DataFrame: Numeric DataFrame with observations as rows and algorithms as columns.

    Raises:
        TypeError: If ``results`` or ``external_results`` is not a ``dict`` or ``pandas.DataFrame``.
        ValueError: If ``aggregate`` is invalid, results are empty/non-finite, algorithm names collide,
            or benchmark problem sets do not match between primary and external results.

    """
    if aggregate is not None and aggregate not in _AGGREGATORS:
        raise ValueError(f"Unsupported aggregate {aggregate!r}; expected one of {tuple(_AGGREGATORS)} or None.")

    primary_df = _normalize_single_source(results, aggregate=aggregate)
    if external_results is None:
        return primary_df

    external_df = _normalize_single_source(external_results, aggregate=aggregate)
    overlap = set(primary_df.columns) & set(external_df.columns)
    if overlap:
        raise ValueError(f'Duplicate algorithm names between results and external_results: {sorted(overlap)}.')

    if set(primary_df.index) != set(external_df.index):
        raise ValueError(
            'Observation/problem indices in external_results must match results: '
            f'expected {list(primary_df.index)}, got {list(external_df.index)}.'
        )

    external_aligned = external_df.loc[primary_df.index]
    return pd.concat([primary_df, external_aligned], axis=1)


def _rankdata(values):
    """Compute 1-based average ranks and tie correction sum ``sum(t^3 - t)``."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    order = np.argsort(arr, kind='mergesort')
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=float)
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        count = j - i
        if count > 1:
            tie_sum += float(count ** 3 - count)
        i = j
    return ranks, tie_sum


def _chi2_sf(x, df):
    """Compute the upper-tail survival probability ``P(Chi2(df) >= x)``."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    y = 0.5 * x
    log_pref = a * math.log(y) - y - math.lgamma(a)
    if y < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        while abs(term) > abs(total) * 1e-15:
            ap += 1.0
            term *= y / ap
            total += term
        p_lower = total * math.exp(log_pref)
        return float(min(1.0, max(0.0, 1.0 - p_lower)))

    fpmin = 1e-300
    b = y + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    i = 0
    delta = 0.0
    while abs(delta - 1.0) > 1e-15:
        i += 1
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = fpmin if abs(d) < fpmin else d
        c = b + an / c
        c = fpmin if abs(c) < fpmin else c
        d = 1.0 / d
        delta = d * c
        h *= delta
    q_upper = math.exp(log_pref) * h
    return float(min(1.0, max(0.0, q_upper)))


def _norm_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _wilcoxon_exact_counts(n):
    """Return subset-sum counts for ranks ``1..n`` using exact integer arithmetic."""
    max_sum = n * (n + 1) // 2
    counts = [0] * (max_sum + 1)
    counts[0] = 1
    cur_max = 0
    for k in range(1, n + 1):
        for s in range(cur_max, -1, -1):
            counts[s + k] += counts[s]
        cur_max += k
    return counts


def friedman_test(results, external_results=None, aggregate='mean', minimize=True):
    """Perform the non-parametric Friedman rank-sum test across algorithms.

    Evaluates the null hypothesis that ``k >= 3`` optimization algorithms achieve
    equivalent performance across ``n >= 2`` benchmark problems/observations.

    Args:
        results (Union[dict, pandas.DataFrame]): Primary benchmark results (e.g. ``Runner.results``).
        external_results (Optional[Union[dict, pandas.DataFrame]]): Optional custom algorithm results.
        aggregate (Optional[str]): Aggregation over repeated runs per problem (default: ``'mean'``).
        minimize (bool): If ``True`` (default), smaller fitness values receive better (lower) ranks.
            Set to ``False`` for maximization problems.

    Returns:
        FriedmanResult: Test statistic, p-value, per-algorithm average ranks, and degrees of freedom.

    Raises:
        ValueError: If fewer than 3 algorithms or fewer than 2 observations are supplied.

    """
    table = extract_fitness_table(results, external_results=external_results, aggregate=aggregate)
    n_blocks, k_algs = table.shape
    if k_algs < 3:
        raise ValueError(f'Friedman test requires at least 3 algorithms; got {k_algs}.')
    if n_blocks < 2:
        raise ValueError(f'Friedman test requires at least 2 observations/problems; got {n_blocks}.')

    data = table.to_numpy(dtype=float)
    ranked_data = data if minimize else -data

    rank_matrix = np.empty_like(ranked_data)
    total_tie_sum = 0.0
    for i in range(n_blocks):
        row_ranks, row_ties = _rankdata(ranked_data[i])
        rank_matrix[i] = row_ranks
        total_tie_sum += row_ties

    rank_sums = np.sum(rank_matrix, axis=0)
    avg_ranks = {alg: float(val) for alg, val in zip(table.columns, rank_sums / n_blocks)}
    df = k_algs - 1

    tie_correction = 1.0 - total_tie_sum / float(n_blocks * k_algs * (k_algs ** 2 - 1))
    if tie_correction <= 0.0:
        return FriedmanResult(statistic=0.0, pvalue=1.0, average_ranks=avg_ranks, df=df)

    raw_stat = (12.0 / (n_blocks * k_algs * (k_algs + 1))) * float(np.sum(rank_sums ** 2)) - 3.0 * n_blocks * (
        k_algs + 1
    )
    statistic = max(0.0, raw_stat / tie_correction)
    pvalue = _chi2_sf(statistic, df)
    return FriedmanResult(statistic=float(statistic), pvalue=pvalue, average_ranks=avg_ranks, df=df)


def wilcoxon_test(x, y, alternative='two-sided', zero_method='wilcox', correction=False, method='auto'):
    """Perform the paired Wilcoxon signed-rank test on two samples.

    Args:
        x (Sequence[float]): First sample of paired observations.
        y (Sequence[float]): Second sample of paired observations (same length as ``x``).
        alternative (str): Alternative hypothesis: ``'two-sided'`` (default), ``'less'`` (``x < y``),
            or ``'greater'`` (``x > y``).
        zero_method (str): How zero differences are handled: ``'wilcox'`` (discard zeros, default)
            or ``'pratt'`` (include zeros during ranking, then drop zero ranks).
        correction (bool): Apply continuity correction (``0.5``) in the normal approximation.
        method (str): P-value computation method: ``'auto'`` (exact when ``n_nonzero <= 25``, no ties,
            and ``zero_method == 'wilcox'``; otherwise normal approximation), ``'exact'``, or ``'approx'``.

    Returns:
        WilcoxonResult: Test statistic, p-value, alternative hypothesis, and non-zero sample size.

    Raises:
        ValueError: If inputs have mismatched/empty shapes, non-finite values, invalid option names,
            or ``method='exact'`` is requested with ties or ``zero_method='pratt'``.

    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"Unsupported alternative {alternative!r}; expected one of {_ALTERNATIVES}.")
    if zero_method not in _ZERO_METHODS:
        raise ValueError(f"Unsupported zero_method {zero_method!r}; expected one of {_ZERO_METHODS}.")
    if method not in _WILCOXON_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {_WILCOXON_METHODS}.")

    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    if arr_x.ndim != 1 or arr_y.ndim != 1 or arr_x.size != arr_y.size or arr_x.size == 0:
        raise ValueError('`x` and `y` must be non-empty 1D sequences of equal length.')
    if not (np.all(np.isfinite(arr_x)) and np.all(np.isfinite(arr_y))):
        raise ValueError('`x` and `y` must contain only finite numbers.')

    diff = arr_x - arr_y
    n_total = diff.size
    nz_mask = diff != 0.0
    n_nonzero = int(np.sum(nz_mask))
    if n_nonzero == 0:
        return WilcoxonResult(statistic=0.0, pvalue=1.0, alternative=alternative, n_nonzero=0)

    d_nz = diff[nz_mask]
    if zero_method == 'wilcox':
        ranks_nz, tie_sum = _rankdata(np.abs(d_nz))
    else:
        ranks_all, _ = _rankdata(np.abs(diff))
        ranks_nz = ranks_all[nz_mask]
        _, tie_sum = _rankdata(np.abs(d_nz))

    r_plus = float(np.sum(ranks_nz[d_nz > 0.0]))
    r_minus = float(np.sum(ranks_nz[d_nz < 0.0]))
    statistic = min(r_plus, r_minus) if alternative == 'two-sided' else r_plus

    has_ties = tie_sum > 0.0
    if method == 'exact':
        if zero_method != 'wilcox' or has_ties:
            raise ValueError("Exact Wilcoxon p-values require `zero_method='wilcox'` and no tied non-zero differences.")
        use_exact = True
    elif method == 'auto':
        use_exact = (zero_method == 'wilcox') and (not has_ties) and (n_nonzero <= 25)
    else:
        use_exact = False

    if use_exact:
        counts = _wilcoxon_exact_counts(n_nonzero)
        total_outcomes = float(1 << n_nonzero)
        r_plus_int = round(r_plus)
        if alternative == 'less':
            pvalue = sum(counts[: r_plus_int + 1]) / total_outcomes
        elif alternative == 'greater':
            pvalue = sum(counts[r_plus_int:]) / total_outcomes
        else:
            t_int = round(min(r_plus, r_minus))
            pvalue = min(1.0, 2.0 * sum(counts[: t_int + 1]) / total_outcomes)
        return WilcoxonResult(statistic=statistic, pvalue=float(pvalue), alternative=alternative, n_nonzero=n_nonzero)

    if zero_method == 'wilcox':
        mean = n_nonzero * (n_nonzero + 1.0) / 4.0
        var = n_nonzero * (n_nonzero + 1.0) * (2.0 * n_nonzero + 1.0) / 24.0 - tie_sum / 48.0
    else:
        n_zero = n_total - n_nonzero
        mean = (n_total * (n_total + 1.0) - n_zero * (n_zero + 1.0)) / 4.0
        var = (
            n_total * (n_total + 1.0) * (2.0 * n_total + 1.0)
            - n_zero * (n_zero + 1.0) * (2.0 * n_zero + 1.0)
        ) / 24.0 - tie_sum / 48.0

    se = math.sqrt(var)
    if alternative == 'two-sided':
        delta = abs(r_plus - mean)
        if correction:
            delta = max(0.0, delta - 0.5)
        pvalue = min(1.0, 2.0 * _norm_sf(delta / se))
    elif alternative == 'less':
        delta = (r_plus - mean) + (0.5 if correction else 0.0)
        pvalue = _norm_cdf(delta / se)
    else:
        delta = (r_plus - mean) - (0.5 if correction else 0.0)
        pvalue = _norm_sf(delta / se)

    return WilcoxonResult(statistic=statistic, pvalue=float(pvalue), alternative=alternative, n_nonzero=n_nonzero)


def _adjust_pvalues(pvalues, p_adjust):
    """Apply multiple-testing p-value correction."""
    m = len(pvalues)
    if p_adjust is None or m <= 1:
        return [float(p) for p in pvalues]
    if p_adjust == 'bonferroni':
        return [float(min(1.0, p * m)) for p in pvalues]

    order = sorted(range(m), key=lambda idx: pvalues[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvalues[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = float(running_max)
    return adjusted


def pairwise_wilcoxon_test(
    results,
    external_results=None,
    aggregate='mean',
    alternative='two-sided',
    zero_method='wilcox',
    correction=False,
    method='auto',
    p_adjust='holm',
):
    """Perform pairwise Wilcoxon signed-rank tests across all algorithm pairs.

    Args:
        results (Union[dict, pandas.DataFrame]): Primary benchmark results (e.g. ``Runner.results``).
        external_results (Optional[Union[dict, pandas.DataFrame]]): Optional custom algorithm results.
        aggregate (Optional[str]): Aggregation over repeated runs per problem (default: ``'mean'``).
        alternative (str): Alternative hypothesis passed to :func:`wilcoxon_test`.
        zero_method (str): Zero-handling strategy passed to :func:`wilcoxon_test`.
        correction (bool): Whether to apply continuity correction in normal approximation.
        method (str): P-value method passed to :func:`wilcoxon_test`.
        p_adjust (Optional[str]): Multiple-comparison adjustment: ``'holm'`` (default),
            ``'bonferroni'``, or ``None``.

    Returns:
        pandas.DataFrame: Table with columns ``algorithm_1``, ``algorithm_2``, ``statistic``,
        ``pvalue``, ``adjusted_pvalue``, and ``n_nonzero``.

    Raises:
        ValueError: If fewer than 2 algorithms are provided or an option is invalid.

    """
    if p_adjust not in _P_ADJUST_METHODS:
        raise ValueError(f"Unsupported p_adjust {p_adjust!r}; expected one of {_P_ADJUST_METHODS}.")

    table = extract_fitness_table(results, external_results=external_results, aggregate=aggregate)
    algorithms = list(table.columns)
    if len(algorithms) < 2:
        raise ValueError(f'Pairwise Wilcoxon test requires at least 2 algorithms; got {len(algorithms)}.')

    rows = []
    raw_pvalues = []
    for alg_1, alg_2 in combinations(algorithms, 2):
        res = wilcoxon_test(
            table[alg_1].to_numpy(dtype=float),
            table[alg_2].to_numpy(dtype=float),
            alternative=alternative,
            zero_method=zero_method,
            correction=correction,
            method=method,
        )
        raw_pvalues.append(res.pvalue)
        rows.append(
            {
                'algorithm_1': alg_1,
                'algorithm_2': alg_2,
                'statistic': res.statistic,
                'pvalue': res.pvalue,
                'adjusted_pvalue': res.pvalue,
                'n_nonzero': res.n_nonzero,
            }
        )

    adjusted = _adjust_pvalues(raw_pvalues, p_adjust)
    for row, adj_p in zip(rows, adjusted):
        row['adjusted_pvalue'] = adj_p
    return pd.DataFrame(rows)
