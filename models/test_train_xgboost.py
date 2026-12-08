import unittest

import numpy as np
import pandas as pd

from scoring import EPS, score
from train_xgboost import (
    END,
    HORIZONS,
    OUT,
    choose_rounds,
    completed_peers,
    evaluate_fold,
    evaluation_bands,
    load_panel,
    normalized,
    prepare,
    read_dev,
    split,
)


class FoldTest(unittest.TestCase):
    def test_embargo_includes_equality_and_month_end_is_exclusive(self):
        times = pd.to_datetime(['2021-02-28 23:54', '2021-02-28 23:55', '2021-02-28 23:59',
                                '2021-03-01 00:00', '2021-04-01 00:00'])
        index = pd.MultiIndex.from_product([times, ['A']], names=['time', 'asset'])
        train, valid = split(pd.DataFrame({'x': range(5)}, index=index),
                             pd.Timestamp('2021-03-01'), pd.Timestamp('2021-04-01'), 5)
        self.assertEqual(train['x'].tolist(), [0])
        self.assertEqual(valid['x'].tolist(), [3])

    def test_completed_peers_do_not_use_this_bar_or_yesterday(self):
        t = pd.to_datetime(['2021-01-04 15:58', '2021-01-04 15:59', '2021-01-05 09:30'])
        values = pd.DataFrame({'A': [3., 10., 100.]}, index=t)
        np.testing.assert_allclose(completed_peers(values)['A'], [np.nan, 3, np.nan])

    def test_frozen_profiles_sparse_assets_and_coverage(self):
        days = pd.bdate_range('2021-01-04', periods=12)
        index = pd.MultiIndex.from_product([days, ['A', 'B']], names=['time', 'asset'])
        frame = pd.DataFrame({'minutes_since_open': 0, 'y': 1., 'l2': 1., 'standardized_volume': np.nan,
                              'volume': np.repeat(np.arange(12.), 2)}, index=index)
        tr, va = frame.iloc[:20].copy(), frame.iloc[20:].copy()
        tr.loc[(slice(None), 'B'), 'y'] = np.nan
        # Unlabeled training observations still count toward the volume profile.
        tr.loc[(days[0], 'A'), 'y'] = np.nan
        va.loc[(days[-1], 'A'), 'l2'] = np.nan
        a, b, counts = prepare(tr, va)
        np.testing.assert_array_equal(counts.loc[['A', 'B']].to_numpy(), [[9, 2, 1, 1], [0, 2, 2, 0]])
        self.assertTrue(a['standardized_volume'].isna().all())
        self.assertAlmostEqual(b['standardized_volume'].iloc[0], (10 - 4.5) / np.std(np.arange(10.), ddof=1))
        _, z = normalized(a.drop(columns='y'), b.drop(columns='y'))
        self.assertEqual(z['asset'].iloc[0], 'A')
        self.assertAlmostEqual(z['z_volume'].iloc[0], (10 - 5) / np.std(np.arange(1., 10.), ddof=1))
        self.assertTrue(z['z_l2'].isna().all())  # constant in training
        self.assertEqual(choose_rounds(a, b, 'per_asset'), 40)

    def test_market_bands_use_previous_bar_and_training_cutoffs(self):
        times = pd.date_range('2021-03-01 10:28', periods=4, freq='min')
        idx = pd.MultiIndex.from_product([times, ['A', 'B']], names=['time', 'asset'])
        train = pd.DataFrame({'l2': np.repeat([1., 2., 3., 4.], 2)}, index=idx)
        valid = pd.DataFrame({'l2': np.repeat([0., 99., 2., 3.], 2),
                              'minutes_since_open': np.repeat([58, 59, 60, 61], 2)}, index=idx)
        result = evaluation_bands(train, valid, idx).xs('A', level='asset')
        self.assertEqual(result['market_rv'].tolist(), ['unknown', 'low', 'high', 'middle'])
        self.assertEqual(result['session'].tolist(), ['first_hour', 'first_hour', 'middle', 'middle'])

    def test_outer_labels_and_later_features_do_not_change_earlier_predictions(self):
        days = pd.bdate_range('2021-01-04', periods=14)
        times = pd.DatetimeIndex([d + pd.Timedelta(hours=10, minutes=i) for d in days for i in range(20)])
        index = pd.MultiIndex.from_product([times, ['A', 'B']], names=['time', 'asset'])
        rng = np.random.default_rng(7)
        cols = ['l2', 'minutes_since_open', 'volume', 'relative_spread', 'spread_change', 'volume_imbalance']
        data = pd.DataFrame(rng.random((len(index), len(cols))), index=index, columns=cols)
        data['minutes_since_open'] = times.minute.repeat(2)
        data['standardized_volume'] = np.nan
        data['y'] = np.log(data['l2'] + 0.1)
        tr, va = split(data, days[-2], days[-1] + pd.Timedelta(days=1), 5)
        _, pred, _, rounds = evaluate_fold(tr, va, 5)
        later = va.copy()
        later['y'] += 20
        later.loc[(times[-1], 'A'), 'volume'] = 1e8
        _, other, _, new_rounds = evaluate_fold(tr, later, 5)
        pd.testing.assert_frame_equal(rounds, new_rounds)
        pd.testing.assert_frame_equal(pred.iloc[:-2], other.iloc[:-2])


class ScoresTest(unittest.TestCase):
    def test_paired_metrics_floor_ranks_and_degenerate_baseline(self):
        y = pd.Series(np.log(np.array([1., 2., 3.]) + EPS))
        pred = pd.DataFrame({'historical': np.log(np.array([0., 1., 2.]) + EPS), 'perfect': y})
        s = score(y, pred)
        self.assertEqual(s.loc['perfect', 'rmse'], 0.)
        self.assertEqual(s.loc['perfect', 'qlike'], 0.)
        np.testing.assert_allclose(s.loc[['perfect'], 'spearman'].to_numpy(), 1.)
        self.assertEqual(s.loc['perfect', 'r2_vs_historical'], 1.)
        self.assertEqual(s.loc['historical', 'n_positive_past'], 2)
        ratio = np.array([1 / EPS**2, 4., 2.25])
        np.testing.assert_allclose(s.loc[['historical'], 'qlike'].to_numpy(), (ratio - np.log(ratio) - 1).mean())
        self.assertTrue(score(y, pred.assign(historical=y))['r2_vs_historical'].isna().all())
        with self.assertRaisesRegex(ValueError, 'row keys'):
            score(y, pred.iloc[::-1])
        with self.assertRaisesRegex(ValueError, 'invalid'):
            score(y, pred.assign(perfect=np.nan))


class PublishedResultsTest(unittest.TestCase):
    def test_each_report_accounts_for_the_same_observations(self):
        totals = pd.read_csv(OUT / 'summary.csv').set_index(['horizon', 'model']).sort_index()
        pieces = pd.read_csv(OUT / 'fold_asset_scores.csv')
        coverage = pd.read_csv(OUT / 'coverage.csv').set_index(['month', 'horizon', 'asset'])
        scored = coverage['scored_rows'].loc[coverage['scored_rows'] > 0].sort_index()
        for _, method in pieces.groupby('model'):
            counts = method.set_index(['month', 'horizon', 'asset'])['n'].sort_index()
            pd.testing.assert_series_equal(counts, scored, check_names=False)
        slices = pd.read_csv(OUT / 'slices.csv')
        for table in [pieces, *[rows for _, rows in slices.groupby('dimension')]]:
            sums = table.groupby(['horizon', 'model'])[['n', 'squared_error_sum', 'abs_error_sum']].sum()
            pd.testing.assert_index_equal(sums.index, totals.index)
            np.testing.assert_array_equal(sums['n'], totals['n'])
            np.testing.assert_allclose(np.sqrt(sums['squared_error_sum'] / sums['n']), totals['rmse'])
            np.testing.assert_allclose(sums['abs_error_sum'] / sums['n'], totals['mae'])


class InputContractTest(unittest.TestCase):
    def test_saved_target_and_model_baseline_against_trade_opens(self):
        # A full session of all tickers: compare direct windows, including close and gap NaNs.
        raw = read_dev('data_prep/trade.parquet').xs('open', axis=1, level=1).loc['2021-06-01']
        returns = np.log(np.asarray(raw / raw.shift(1)))
        for h in HORIZONS:
            panel = load_panel(h)
            self.assertLess(panel.index.get_level_values('time').max(), END)
            day = panel.loc[(slice(raw.index[0], raw.index[-1]), slice(None)), :]
            norm = np.sqrt((np.lib.stride_tricks.sliding_window_view(returns, h, axis=0)**2).sum(axis=-1))
            hist = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns)
            hist.iloc[h-1:] = norm
            for name, expected in [('l2', hist), ('y', np.log(hist.shift(-h) + EPS))]:
                actual = day[name].unstack('asset').reindex(columns=raw.columns)
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10, equal_nan=True)
