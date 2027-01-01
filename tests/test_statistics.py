import numpy as np
import pandas as pd
import pytest

import niapy
from niapy.util.statistics import (
    FriedmanResult,
    WilcoxonResult,
    _chi2_sf,
    extract_fitness_table,
    friedman_test,
    pairwise_wilcoxon_test,
    wilcoxon_test,
)


def _sample_runner_results():
    return {
        'AlgA': {
            'sphere': [(np.array([0.1, 0.2]), 1.0), (np.array([0.0, 0.1]), 1.4)],
            'ackley': [(np.array([0.2, 0.3]), 2.0), (np.array([0.1, 0.2]), 2.4)],
            'rastrigin': [(np.array([0.3, 0.4]), 3.0), (np.array([0.2, 0.3]), 3.4)],
            'griewank': [(np.array([0.4, 0.5]), 4.0), (np.array([0.3, 0.4]), 4.4)],
        },
        'AlgB': {
            'sphere': [(np.array([1.0, 1.0]), 2.0), (np.array([1.1, 0.9]), 2.6)],
            'ackley': [(np.array([1.0, 1.0]), 3.5), (np.array([1.1, 0.9]), 3.9)],
            'rastrigin': [(np.array([1.0, 1.0]), 4.5), (np.array([1.1, 0.9]), 5.1)],
            'griewank': [(np.array([1.0, 1.0]), 6.0), (np.array([1.1, 0.9]), 6.4)],
        },
    }


def _sample_external_results():
    # Reversed problem key order to verify automatic alignment.
    return {
        'CustomAlg': {
            'griewank': [9.0, 9.2],
            'rastrigin': [7.0, 7.2],
            'ackley': [5.0, 5.2],
            'sphere': [3.0, 3.2],
        }
    }


class TestExtractFitnessTable:
    def test_runner_and_external_nested_dicts_and_aggregations(self):
        runner_res = _sample_runner_results()
        ext_res = _sample_external_results()

        mean_df = extract_fitness_table(runner_res, external_results=ext_res, aggregate='mean')
        assert list(mean_df.columns) == ['AlgA', 'AlgB', 'CustomAlg']
        assert list(mean_df.index) == ['sphere', 'ackley', 'rastrigin', 'griewank']
        assert mean_df.loc['sphere', 'AlgA'] == pytest.approx(1.2)
        assert mean_df.loc['sphere', 'CustomAlg'] == pytest.approx(3.1)

        min_df = extract_fitness_table(runner_res, external_results=ext_res, aggregate='min')
        assert min_df.loc['sphere', 'AlgA'] == pytest.approx(1.0)
        max_df = extract_fitness_table(runner_res, external_results=ext_res, aggregate='max')
        assert max_df.loc['sphere', 'AlgA'] == pytest.approx(1.4)
        median_df = extract_fitness_table(runner_res, external_results=ext_res, aggregate='median')
        assert median_df.loc['sphere', 'AlgB'] == pytest.approx(2.3)

    def test_aggregate_none_expands_runs_and_single_run(self):
        runner_res = _sample_runner_results()
        ext_res = _sample_external_results()
        expanded = extract_fitness_table(runner_res, external_results=ext_res, aggregate=None)
        assert expanded.shape == (8, 3)
        assert list(expanded.index[:2]) == ['sphere[0]', 'sphere[1]']
        assert expanded.loc['sphere[1]', 'CustomAlg'] == pytest.approx(3.2)

        single_run = {
            'AlgA': {'sphere': (np.array([0.0]), 1.5), 'ackley': 2.5},
            'AlgB': {'sphere': 2.0, 'ackley': 3.5},
        }
        single_df = extract_fitness_table(single_run, aggregate=None)
        assert list(single_df.index) == ['sphere', 'ackley']
        assert single_df.loc['sphere', 'AlgA'] == pytest.approx(1.5)

    def test_flat_dict_and_dataframe_and_json_roundtrip(self, tmp_path):
        flat = {'AlgA': [1.0, 2.0, 3.0], 'AlgB': [2.0, 3.0, 4.0]}
        ext_flat = {'Custom': [3.0, 4.0, 5.0]}
        df_flat = extract_fitness_table(flat, external_results=ext_flat)
        assert df_flat.shape == (3, 3)
        assert df_flat.loc[1, 'Custom'] == pytest.approx(4.0)

        # Simulate Runner JSON export round-trip where tuples become lists [[x_list, fitness], ...].
        runner_df = pd.DataFrame.from_dict(_sample_runner_results())
        json_path = tmp_path / 'results.json'
        runner_df.to_json(json_path)
        reloaded_df = pd.read_json(json_path)
        parsed = extract_fitness_table(reloaded_df, external_results=_sample_external_results())
        assert parsed.shape == (4, 3)
        assert parsed.loc['ackley', 'AlgA'] == pytest.approx(2.2)
        assert parsed.loc['ackley', 'CustomAlg'] == pytest.approx(5.1)

    def test_validation_errors(self):
        with pytest.raises(ValueError, match='Unsupported aggregate'):
            extract_fitness_table(_sample_runner_results(), aggregate='sum')
        with pytest.raises(TypeError, match='dict or pandas.DataFrame'):
            extract_fitness_table([1.0, 2.0])
        with pytest.raises(ValueError, match='must not be empty'):
            extract_fitness_table({})
        with pytest.raises(ValueError, match='must not be empty'):
            extract_fitness_table(pd.DataFrame())
        with pytest.raises(ValueError, match='unique'):
            extract_fitness_table(pd.DataFrame({'A': [1.0, 2.0]}, index=['p1', 'p1']))
        with pytest.raises(ValueError, match='unique'):
            extract_fitness_table(pd.DataFrame([[1.0, 2.0]], columns=['A', 'A'], index=['p1']))
        with pytest.raises(ValueError, match='non-empty dict'):
            extract_fitness_table({'AlgA': {'p1': [1.0]}, 'AlgB': {}})
        with pytest.raises(ValueError, match='Problem mismatch'):
            extract_fitness_table({'AlgA': {'p1': [1.0]}, 'AlgB': {'p2': [2.0]}})
        with pytest.raises(ValueError, match='same number of observations'):
            extract_fitness_table({'AlgA': [1.0, 2.0], 'AlgB': [1.0]})
        with pytest.raises(ValueError, match='same number of runs'):
            extract_fitness_table({'AlgA': {'p1': [1.0, 2.0]}, 'AlgB': {'p1': [1.0]}}, aggregate=None)
        with pytest.raises(ValueError, match='Duplicate algorithm'):
            extract_fitness_table({'AlgA': [1.0, 2.0]}, external_results={'AlgA': [2.0, 3.0]})
        with pytest.raises(ValueError, match='indices in external_results must match'):
            extract_fitness_table(
                {'AlgA': {'p1': [1.0], 'p2': [2.0]}},
                external_results={'Ext': {'p1': [1.5], 'p3': [2.5]}},
            )
        with pytest.raises(ValueError, match='must not be empty'):
            extract_fitness_table({'AlgA': {'p1': []}})
        with pytest.raises(ValueError, match='finite'):
            extract_fitness_table({'AlgA': {'p1': float('nan')}})
        with pytest.raises(ValueError, match='finite'):
            extract_fitness_table({'AlgA': {'p1': (np.array([0.0]), float('inf'))}})
        with pytest.raises(ValueError, match='finite'):
            extract_fitness_table({'AlgA': {'p1': [1.0, float('nan')]}})
        with pytest.raises(ValueError, match='Unsupported result entry'):
            extract_fitness_table({'AlgA': {'p1': ['bad']}})
        with pytest.raises(ValueError, match='Unsupported result value'):
            extract_fitness_table({'AlgA': {'p1': 'bad'}})


class TestFriedmanTest:
    def test_friedman_strict_ordering_and_maximization(self):
        res_min = friedman_test(_sample_runner_results(), external_results=_sample_external_results(), minimize=True)
        assert isinstance(res_min, FriedmanResult)
        assert res_min.df == 2
        assert res_min.statistic == pytest.approx(8.0, rel=1e-12)
        assert res_min.pvalue == pytest.approx(np.exp(-4.0), rel=1e-12)
        assert res_min.average_ranks == {'AlgA': 1.0, 'AlgB': 2.0, 'CustomAlg': 3.0}

        res_max = friedman_test(_sample_runner_results(), external_results=_sample_external_results(), minimize=False)
        assert res_max.statistic == pytest.approx(res_min.statistic, rel=1e-12)
        assert res_max.average_ranks == {'AlgA': 3.0, 'AlgB': 2.0, 'CustomAlg': 1.0}

    def test_friedman_with_ties_matches_reference(self):
        # Reference verified against scipy.stats.friedmanchisquare:
        # stat = 5.444444444444444, p = 0.06572852861653042
        data = {
            'A': [1.0, 2.0, 3.0, 1.0, 2.0],
            'B': [2.0, 2.0, 4.0, 3.0, 3.0],
            'C': [3.0, 4.0, 3.0, 2.0, 4.0],
        }
        res = friedman_test(data)
        assert res.statistic == pytest.approx(5.444444444444444, rel=1e-12)
        assert res.pvalue == pytest.approx(0.06572852861653042, rel=1e-11)

    def test_friedman_small_stat_series_branch_and_all_tied(self):
        # Triggers series branch (y < a + 1) in _chi2_sf for df=4 (a=2) with small chi2.
        data = {
            'A': [1.0, 2.0, 3.0, 4.0, 5.0],
            'B': [2.0, 3.0, 4.0, 5.0, 1.0],
            'C': [3.0, 4.0, 5.0, 1.0, 2.0],
            'D': [4.0, 5.0, 1.0, 2.0, 3.0],
            'E': [5.0, 1.0, 2.0, 3.0, 4.0],
        }
        res = friedman_test(data)
        assert res.statistic == pytest.approx(0.0, abs=1e-12)
        assert res.pvalue == pytest.approx(1.0, abs=1e-12)
        assert _chi2_sf(1.0, 4) == pytest.approx(0.9097959895689501, rel=1e-12)

        all_tied = {
            'A': [1.0, 2.0, 3.0],
            'B': [1.0, 2.0, 3.0],
            'C': [1.0, 2.0, 3.0],
        }
        res_tied = friedman_test(all_tied)
        assert res_tied.statistic == 0.0
        assert res_tied.pvalue == 1.0
        assert res_tied.average_ranks == {'A': 2.0, 'B': 2.0, 'C': 2.0}

    def test_friedman_validation_errors(self):
        with pytest.raises(ValueError, match='at least 3 algorithms'):
            friedman_test({'A': [1.0, 2.0], 'B': [2.0, 3.0]})
        with pytest.raises(ValueError, match='at least 2 observations'):
            friedman_test({'A': [1.0], 'B': [2.0], 'C': [3.0]})


class TestWilcoxonTest:
    def test_exact_and_approx_match_reference(self):
        x = [1.0, 2.5, 0.8, 3.1, 4.0, 2.2, 1.9, 5.1]
        y = [1.1, 2.1, 1.4, 3.9, 5.0, 3.4, 3.3, 6.8]

        r_ex_2 = wilcoxon_test(x, y, alternative='two-sided', method='exact')
        assert isinstance(r_ex_2, WilcoxonResult)
        assert r_ex_2.statistic == pytest.approx(2.0)
        assert r_ex_2.pvalue == pytest.approx(0.0234375, rel=1e-12)
        assert r_ex_2.n_nonzero == 8

        r_ex_l = wilcoxon_test(x, y, alternative='less', method='auto')
        assert r_ex_l.statistic == pytest.approx(2.0)
        assert r_ex_l.pvalue == pytest.approx(0.01171875, rel=1e-12)

        r_ex_g = wilcoxon_test(x, y, alternative='greater', method='exact')
        assert r_ex_g.statistic == pytest.approx(2.0)
        assert r_ex_g.pvalue == pytest.approx(0.9921875, rel=1e-12)

        r_ap_2 = wilcoxon_test(x, y, alternative='two-sided', method='approx', correction=False)
        assert r_ap_2.pvalue == pytest.approx(0.0250618443438836, rel=1e-12)
        r_ap_2c = wilcoxon_test(x, y, alternative='two-sided', method='approx', correction=True)
        assert r_ap_2c.pvalue == pytest.approx(0.0299739735865558, rel=1e-12)

        r_ap_l = wilcoxon_test(x, y, alternative='less', method='approx', correction=False)
        assert r_ap_l.pvalue == pytest.approx(0.0125309221719418, rel=1e-12)
        r_ap_lc = wilcoxon_test(x, y, alternative='less', method='approx', correction=True)
        assert r_ap_lc.pvalue == pytest.approx(0.0149869867932779, rel=1e-12)

        r_ap_g = wilcoxon_test(x, y, alternative='greater', method='approx', correction=False)
        assert r_ap_g.pvalue == pytest.approx(0.987469077828058, rel=1e-12)
        r_ap_gc = wilcoxon_test(x, y, alternative='greater', method='approx', correction=True)
        assert r_ap_gc.pvalue == pytest.approx(0.989568708833617, rel=1e-12)

    def test_zeros_ties_and_pratt(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        y = [1.0, 1.5, 3.5, 3.5, 6.0, 5.0, 7.0, 9.0]

        r_w = wilcoxon_test(x, y, zero_method='wilcox', alternative='two-sided', method='auto')
        assert r_w.statistic == pytest.approx(9.0)
        assert r_w.pvalue == pytest.approx(0.747730164624, rel=1e-10)
        assert r_w.n_nonzero == 6

        r_p = wilcoxon_test(x, y, zero_method='pratt', alternative='two-sided', method='auto')
        assert r_p.statistic == pytest.approx(15.0)
        assert r_p.pvalue == pytest.approx(0.829896383209, rel=1e-10)
        assert r_p.n_nonzero == 6

        r_zero = wilcoxon_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert r_zero == WilcoxonResult(statistic=0.0, pvalue=1.0, alternative='two-sided', n_nonzero=0)

    def test_wilcoxon_validation_errors(self):
        with pytest.raises(ValueError, match='Unsupported alternative'):
            wilcoxon_test([1.0, 2.0], [2.0, 3.0], alternative='both')
        with pytest.raises(ValueError, match='Unsupported zero_method'):
            wilcoxon_test([1.0, 2.0], [2.0, 3.0], zero_method='zsplit')
        with pytest.raises(ValueError, match='Unsupported method'):
            wilcoxon_test([1.0, 2.0], [2.0, 3.0], method='mc')
        with pytest.raises(ValueError, match='equal length'):
            wilcoxon_test([1.0, 2.0], [1.0])
        with pytest.raises(ValueError, match='finite'):
            wilcoxon_test([1.0, float('nan')], [1.0, 2.0])
        with pytest.raises(ValueError, match='Exact Wilcoxon'):
            wilcoxon_test([1.0, 2.0, 3.0], [0.0, 1.0, 2.0], method='exact')
        with pytest.raises(ValueError, match='Exact Wilcoxon'):
            wilcoxon_test([1.0, 2.0, 3.0], [1.0, 1.5, 2.0], zero_method='pratt', method='exact')


class TestPairwiseWilcoxonAndRunnerIntegration:
    def test_pairwise_wilcoxon_adjustments(self):
        data = {
            'A': [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
            'B': [2.0, 2.2, 2.5, 2.8, 3.1, 3.5, 4.0, 4.6],
            'C': [2.1, 2.0, 2.6, 2.7, 3.2, 3.4, 4.1, 4.5],
        }
        df_holm = pairwise_wilcoxon_test(data, p_adjust='holm')
        df_bonf = pairwise_wilcoxon_test(data, p_adjust='bonferroni')
        df_none = pairwise_wilcoxon_test(data, p_adjust=None)

        assert list(df_holm.columns) == [
            'algorithm_1',
            'algorithm_2',
            'statistic',
            'pvalue',
            'adjusted_pvalue',
            'n_nonzero',
        ]
        assert len(df_holm) == 3
        np.testing.assert_allclose(df_none['adjusted_pvalue'], df_none['pvalue'])
        np.testing.assert_allclose(df_bonf['adjusted_pvalue'], np.minimum(1.0, df_none['pvalue'] * 3))
        assert np.all(df_holm['adjusted_pvalue'] >= df_holm['pvalue'] - 1e-15)
        assert np.all(df_holm['adjusted_pvalue'] <= df_bonf['adjusted_pvalue'] + 1e-15)

        two_alg = pairwise_wilcoxon_test({'A': data['A'], 'B': data['B']}, p_adjust='holm')
        assert len(two_alg) == 1
        assert two_alg.loc[0, 'adjusted_pvalue'] == pytest.approx(two_alg.loc[0, 'pvalue'])

        with pytest.raises(ValueError, match='Unsupported p_adjust'):
            pairwise_wilcoxon_test(data, p_adjust='fdr')
        with pytest.raises(ValueError, match='at least 2 algorithms'):
            pairwise_wilcoxon_test({'A': data['A']})

    def test_runner_evaluate_statistics_with_external_results(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        runner = niapy.Runner(
            dimension=5,
            max_evals=40,
            runs=2,
            algorithms=['DifferentialEvolution', 'GreyWolfOptimizer'],
            problems=['sphere', 'ackley', 'rastrigin'],
        )
        with pytest.raises(RuntimeError, match='Call `run\\(\\)`'):
            runner.evaluate_statistics()

        runner.run(export='json')

        # 2 algorithms: Friedman returns None, pairwise Wilcoxon has 1 pair.
        two_alg_eval = runner.evaluate_statistics()
        assert two_alg_eval['friedman'] is None
        assert len(two_alg_eval['wilcoxon']) == 1

        # Merge external/custom algorithm results outside NiaPy -> 3 algorithms -> Friedman + 3 Wilcoxon pairs.
        external = {
            'MyCustomOptimizer': {
                'sphere': [1e-3, 2e-3],
                'ackley': [1e-2, 2e-2],
                'rastrigin': [1e-1, 2e-1],
            }
        }
        full_eval = runner.evaluate_statistics(external_results=external)
        assert list(full_eval['table'].columns) == [
            'DifferentialEvolution',
            'GreyWolfOptimizer',
            'MyCustomOptimizer',
        ]
        assert isinstance(full_eval['friedman'], FriedmanResult)
        assert full_eval['friedman'].df == 2
        assert 0.0 <= full_eval['friedman'].pvalue <= 1.0
        assert len(full_eval['wilcoxon']) == 3
