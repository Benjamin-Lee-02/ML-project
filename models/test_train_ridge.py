import unittest

import numpy as np
import pandas as pd

from train_ridge import (ALPHAS, FALLBACK_ALPHA, OUT, QUOTE_FEATURES, ROOT, Ridge,
                         choose_alpha, design, evaluate_fold, split)


def synthetic(days=14, minutes=20, assets=('A', 'B'), seed=7):
    """A small panel with the columns load_panel produces for H=5."""
    days = pd.bdate_range('2021-01-04', periods=days)
    times = pd.DatetimeIndex([d + pd.Timedelta(hours=10, minutes=i) for d in days for i in range(minutes)])
    index = pd.MultiIndex.from_product([times, list(assets)], names=['time', 'asset'])
    rng = np.random.default_rng(seed)
    n = len(index)
    data = pd.DataFrame({
        'l2': rng.random(n) * 0.01, 'l2_15': rng.random(n) * 0.02, 'l2_30': rng.random(n) * 0.03,
        'log_returns': rng.normal(0, 0.003, n), 'rolling_range': rng.random(n) * 0.01,
        'volume': rng.integers(100, 10_000, n).astype(float), 'standardized_volume': np.nan,
        'num_ticks': rng.integers(1, 500, n).astype(float),
        'relative_spread': rng.random(n) * 1e-3, 'spread_change': rng.normal(0, 1e-4, n),
        'volume_imbalance': rng.uniform(-1, 1, n), 'cross_asset_l2': rng.random(n) * 0.01,
        'cross_asset_returns': rng.normal(0, 0.002, n),
        'minutes_since_open': np.repeat(times.minute + 30, len(assets)),
        'day_of_week': np.repeat(times.day_of_week, len(assets)),
    }, index=index)
    angle = 2 * np.pi * data['minutes_since_open'] / 390
    data['time_sin'], data['time_cos'] = np.sin(angle), np.cos(angle)
    data['y'] = np.log(data['l2'] + 0.002) + 0.1 * rng.normal(size=n)
    return data, days, times


class RidgeTest(unittest.TestCase):
    def test_closed_form_matches_augmented_least_squares(self):
        data, *_ = synthetic(days=3)
        model = Ridge('pooled').fit(data, (1e-3, 0.5))
        m = model._matrix(model._features(data.drop(columns='y'), fit=False))
        y = data['y'].to_numpy() - data['y'].mean()
        for alpha in (1e-3, 0.5):
            n, p = m.shape
            a = np.vstack([m / np.sqrt(n), np.sqrt(alpha) * np.eye(p)])
            b = np.concatenate([y / np.sqrt(n), np.zeros(p)])
            expected = np.linalg.lstsq(a, b, rcond=None)[0]
            # Fitted values are well determined even along near-collinear directions.
            np.testing.assert_allclose(m @ model.coef[alpha], m @ expected, atol=1e-7)
            np.testing.assert_allclose(model.coef[alpha], expected, atol=1e-3)

    def test_preprocessing_is_fitted_on_training_rows_only(self):
        data, *_ = synthetic(days=3)
        train, valid = data.iloc[:-2].copy(), data.iloc[-2:].copy()
        train.loc[train.index[:5], 'relative_spread'] = np.nan
        model = Ridge('pooled').fit(train, (1.0,))
        col = model.columns.index('log_volume')
        valid['volume'] = [1e12, np.nan]
        m = model._matrix(model._features(valid.drop(columns='y'), fit=False))
        # Extreme held-out values are capped at the training quantile; volume had no
        # missing training rows, so a missing held-out value gets the training median.
        upper = (model.upper['log_volume'] - model.mean[col]) / model.scale[col]
        median = (model.median['log_volume'] - model.mean[col]) / model.scale[col]
        np.testing.assert_allclose(m[:, col], [upper, median])
        self.assertIn('missing_log_relative_spread', model.columns)
        self.assertNotIn('missing_log_volume', model.columns)

    def test_asset_normalization_and_no_quote_columns(self):
        data, *_ = synthetic(days=3)
        model = Ridge('pooled_asset_norm').fit(data, (1.0,))
        a = data.xs('A', level='asset', drop_level=False)
        expected = (np.log1p(a['volume']) - np.log1p(a['volume']).mean()) / np.log1p(a['volume']).std()
        z = model._features(a.drop(columns='y'), fit=False)['z_log_volume']
        np.testing.assert_allclose(z, expected)
        self.assertIn('asset_A', model.columns)
        cols = Ridge('pooled_no_quotes').fit(data, (1.0,)).columns
        self.assertFalse(set(cols) & {*QUOTE_FEATURES, 'z_log_relative_spread'})
        self.assertIn('z_log_volume', cols)

    def test_zero_history_is_flagged_and_capped(self):
        data, *_ = synthetic(days=2)
        data.iloc[0, data.columns.get_loc('l2')] = 0.0
        x = design(data.drop(columns='y'))
        self.assertEqual(x['l2_zero'].iloc[0], 1.0)
        self.assertEqual(x['l2_zero'].iloc[1:].sum(), 0.0)
        self.assertEqual(x['weekday_1'].iloc[0], 0.0)  # 2021-01-04 is a Monday.

    def test_alpha_selection(self):
        data, *_ = synthetic(days=3)
        self.assertEqual(choose_alpha(data.iloc[:50], data.iloc[50:], 'pooled'), FALLBACK_ALPHA)
        alpha = choose_alpha(data.iloc[:150], data.iloc[150:], 'per_asset')
        self.assertIn(alpha, ALPHAS)

    def test_outer_labels_and_later_features_do_not_change_earlier_predictions(self):
        data, days, times = synthetic()
        tr, va = split(data, days[-2], days[-1] + pd.Timedelta(days=1), 5)
        _, pred, _, alphas, coefs = evaluate_fold(tr, va, 5)
        later = va.copy()
        later['y'] += 20
        later.loc[(times[-1], 'A'), 'volume'] = 1e8
        _, other, _, new_alphas, new_coefs = evaluate_fold(tr, later, 5)
        pd.testing.assert_frame_equal(alphas, new_alphas)
        pd.testing.assert_frame_equal(coefs, new_coefs)
        pd.testing.assert_frame_equal(pred.iloc[:-2], other.iloc[:-2])
        self.assertFalse(pred.isna().any().any())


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

    def test_same_cohort_and_baseline_as_other_models(self):
        ridge = pd.read_csv(OUT / 'coverage.csv')
        for other in ('xgboost', 'historical_baseline'):
            pd.testing.assert_frame_equal(ridge, pd.read_csv(ROOT / f'models/results/{other}/coverage.csv'))
        mine = pd.read_csv(OUT / 'summary.csv').set_index(['horizon', 'model']).xs('historical', level='model')
        base = pd.read_csv(ROOT / 'models/results/historical_baseline/summary.csv').set_index('horizon')
        np.testing.assert_allclose(mine[['n', 'rmse', 'mae']], base[['n', 'rmse', 'mae']])
