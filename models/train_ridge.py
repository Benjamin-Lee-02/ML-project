"""Development-only ridge regression comparison for §5.2 of intraday_project.pdf.

Mirrors train_xgboost.py: same inputs, outer folds, inner selection split, paired
validation cohort and reports, so ridge, XGBoost and the historical baseline are
scored on identical asset-minutes. Needs only NumPy, pandas and PyArrow.
"""
import numpy as np
import pandas as pd

from scoring import EPS, score
from validation import (HORIZONS, ROOT, VALIDATION_MONTHS, aligned_values,
                        evaluation_bands, historical_forecast, paired_cohort,
                        read_dev, split, target_panel)

OUT = ROOT / 'models/results/ridge'
# Penalty on the mean squared error of standardized features, so the grid does not
# depend on the number of training rows: minimize mean((y - Xb)^2) + alpha * |b|^2.
ALPHAS = tuple(10.0 ** np.arange(-8, 3))
TOLERANCE = 1e-3  # Relative inner-MSE tie band when choosing alpha.
FALLBACK_ALPHA = 1e-3
CLIP = (0.001, 0.999)  # Training-quantile winsorization limits.

# Same raw inputs as train_xgboost.py.
FAMILIES = {
    'price_volatility': ('l2', 'log_returns', 'rolling_range'),
    'trading_activity': ('volume', 'standardized_volume', 'num_ticks'),
    'quote_liquidity': ('relative_spread', 'spread_change', 'volume_imbalance'),
    'calendar_cross_asset': ('cross_asset_l2', 'cross_asset_returns'),
}
CALENDAR = ['minutes_since_open', 'day_of_week', 'time_sin', 'time_cos']
QUOTES = list(FAMILIES['quote_liquidity'])
# Quote-derived design columns removed by the no-quote pipeline.
QUOTE_FEATURES = ['log_relative_spread', 'spread_change', 'abs_spread_change',
                  'volume_imbalance', 'abs_volume_imbalance']
# Ticker-relative z-scores (on log scale) added by the asset-normalized pipelines.
NORMALIZE = ['log_l2', 'log_rolling_range', 'log_volume', 'log_num_ticks', 'log_relative_spread']
PIPELINES = ('pooled', 'pooled_asset_norm', 'pooled_no_quotes')


def completed_peers(wide):
    # First trades of different assets in the same minute need not arrive in order.
    return wide.groupby(wide.index.normalize()).shift(1)


def load_panel(h):
    target, panel = target_panel(h)

    def add(name, wide):
        panel[name] = aligned_values(target, wide, name, 'float64' if name == 'l2' else 'float32')

    for group, names in FAMILIES.items():
        for name in names:
            wide = read_dev(f'features/{group}/{name}.parquet')
            if name == 'l2':
                for window in HORIZONS:
                    if window != h:
                        add(f'l2_{window}', wide[window])
            current = wide[h]
            add(name, completed_peers(current) if name.startswith('cross_asset_') else current)
    cal = read_dev('features/calendar_cross_asset/calendar.parquet')
    if not cal.index.equals(target.index):
        raise ValueError('Calendar timestamps do not match target')
    for name in CALENDAR:
        panel[name] = np.repeat(cal[name].to_numpy(dtype='float32'), len(target.columns))
    if (panel['l2'] < 0).any():
        raise ValueError('Negative historical volatility')
    return panel.replace([np.inf, -np.inf], np.nan)


def prepare(train, valid):
    """Training-only time-of-day volume profile, frozen for the held-out rows."""
    keys = ['asset', 'minutes_since_open']
    profile = train.groupby(keys)['volume'].agg(['mean', 'std', 'count'])
    scale = profile['std'].where((profile['count'] >= 10) & (profile['std'] > 0))
    tr, paired, coverage = paired_cohort(train, valid)
    lookup = pd.MultiIndex.from_arrays([paired.index.get_level_values('asset'),
                                        paired['minutes_since_open']], names=keys)
    centered = paired['volume'].to_numpy() - profile['mean'].reindex(lookup).to_numpy()
    return tr, paired.assign(standardized_volume=centered / scale.reindex(lookup).to_numpy()), coverage


def design(frame):
    """Row-wise transforms that make the predictors suit a linear model of log RV.

    Nothing here is fitted, so it cannot leak across folds.
    """
    f = frame.astype({c: 'float64' for c in frame.columns if c != 'y'})
    x = {}
    for col in [c for c in f.columns if c == 'l2' or c.startswith('l2_')]:
        x[f'log_{col}'] = np.log(f[col] + EPS)
    x['l2_zero'] = (f['l2'] == 0).astype(float).where(f['l2'].notna())
    for col in ('rolling_range', 'relative_spread', 'cross_asset_l2'):
        if col in f:
            x[f'log_{col}'] = np.log(f[col] + EPS)
    for col in ('volume', 'num_ticks'):
        x[f'log_{col}'] = np.log1p(f[col])
    x['standardized_volume'] = f['standardized_volume']
    # Volatility responds to the size of moves; the sign carries the leverage effect.
    for col in ('log_returns', 'cross_asset_returns', 'spread_change', 'volume_imbalance'):
        if col in f:
            x[col] = f[col]
            x[f'abs_{col}'] = f[col].abs()
    # Flexible time of day: two harmonics plus the open, and weekday dummies (Monday omitted).
    s, c = f['time_sin'], f['time_cos']
    x.update(time_sin=s, time_cos=c, time_sin2=2 * s * c, time_cos2=c * c - s * s,
             minutes_since_open=f['minutes_since_open'],
             first_15_minutes=(f['minutes_since_open'] < 15).astype(float))
    for day in range(1, 5):
        x[f'weekday_{day}'] = (f['day_of_week'] == day).astype(float)
    return pd.DataFrame(x, index=frame.index)


class Ridge:
    """Training-only winsorizing, imputation, scaling and a closed-form ridge fit."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def _features(self, frame, fit):
        x = design(frame)
        if self.pipeline == 'pooled_no_quotes':
            x = x.drop(columns=QUOTE_FEATURES)
        if self.pipeline in ('pooled_asset_norm', 'pooled_no_quotes'):
            asset = frame.index.get_level_values('asset')
            cols = [c for c in NORMALIZE if c in x]  # No spread z-score without quotes.
            if fit:
                groups = x[cols].groupby(asset)
                self.asset_mean, std = groups.mean(), groups.std()
                self.asset_scale = std.where(std > 0)
            mean = self.asset_mean.reindex(asset).to_numpy()
            scale = self.asset_scale.reindex(asset).to_numpy()
            z = pd.DataFrame((x[cols].to_numpy() - mean) / scale, index=x.index,
                             columns=[f'z_{c}' for c in cols])
            dummies = pd.DataFrame({f'asset_{a}': (asset == a).astype(float)
                                    for a in self.asset_mean.index}, index=x.index)
            x = pd.concat([x, z, dummies], axis=1)
        return x

    def _matrix(self, x):
        x = x.clip(self.lower, self.upper, axis=1)
        flags = x[self.flagged].isna().astype(float).add_prefix('missing_')
        x = pd.concat([x.fillna(self.median), flags], axis=1)
        return (x.to_numpy() - self.mean) / self.scale

    def fit(self, train, alphas):
        x = self._features(train.drop(columns='y'), fit=True)
        self.lower, self.upper = x.quantile(CLIP[0]), x.quantile(CLIP[1])
        clipped = x.clip(self.lower, self.upper, axis=1)
        # Columns never observed in training are imputed with 0 and become constant.
        self.median = clipped.median().fillna(0.0)
        self.flagged = [c for c in x.columns if x[c].isna().any() and x[c].notna().any()]
        flags = clipped[self.flagged].isna().astype(float).add_prefix('missing_')
        raw = pd.concat([clipped.fillna(self.median), flags], axis=1)
        self.columns = list(raw.columns)
        values = raw.to_numpy()
        self.mean = values.mean(axis=0)
        std = values.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        m = (values - self.mean) / self.scale
        y = train['y'].to_numpy(dtype=float)
        self.intercept = y.mean()
        n = len(y)
        gram, cross = m.T @ m / n, m.T @ (y - self.intercept) / n
        values, vectors = np.linalg.eigh(gram)
        rotated = vectors.T @ cross
        # Constant columns give zero eigenvalues; take the minimum-norm solution there.
        null = values <= 1e-10 * max(values.max(), 1.0)

        def solve(a):
            denom = np.where(null, 1.0, values + a)
            return vectors @ np.where(null & (a == 0), 0.0, rotated / denom)
        self.coef = {a: solve(a) for a in alphas}
        return self

    def predict(self, frame):
        m = self._matrix(self._features(frame.drop(columns='y', errors='ignore'), fit=False))
        return {a: self.intercept + m @ b for a, b in self.coef.items()}

    def coefficients(self, alpha):
        return pd.Series(self.coef[alpha], index=pd.Index(self.columns, name='feature'))


def choose_alpha(train, valid, pipeline):
    # With a sparse inner fold, do not pick a penalty from a handful of observations.
    if len(train) < 100 or len(valid) < 20:
        return FALLBACK_ALPHA
    pred = Ridge(pipeline).fit(train, ALPHAS).predict(valid)
    y = valid['y'].to_numpy()
    mse = {a: np.mean((pred[a] - y)**2) for a in ALPHAS}
    # The curve is flat for small penalties; take the strongest one within TOLERANCE of the best.
    best = min(mse.values())
    return max(a for a in ALPHAS if mse[a] <= best * (1 + TOLERANCE))


def evaluate_fold(raw_train, raw_valid, h):
    train, valid, coverage = prepare(raw_train, raw_valid)
    if valid.empty:
        raise ValueError('No eligible validation observations')
    days = pd.DatetimeIndex(raw_train.index.unique('time')).normalize().unique().sort_values()
    # Use the last five training sessions, never the outer validation month, for selection.
    if len(days) <= 5:
        raise ValueError('Need more than five training sessions for inner validation')
    a, b = split(raw_train, days[-5], days[-1] + pd.Timedelta(days=1), h)
    inner_train, inner_valid, _ = prepare(a, b)
    predictions = historical_forecast(valid)
    choices, coefs = [], []

    def fit(tr, va, it, iv, pipeline, asset):
        alpha = choose_alpha(it, iv, pipeline)
        model = Ridge('per_asset' if asset != 'ALL' else pipeline).fit(tr, (alpha,))
        choices.append((asset, pipeline, len(it), len(iv), alpha))
        coefs.append(model.coefficients(alpha).rename('coefficient').reset_index().assign(
            asset=asset, model=pipeline, alpha=alpha, intercept=model.intercept))
        return model.predict(va)[alpha]

    for name in PIPELINES:
        predictions[name] = fit(train, valid, inner_train, inner_valid, name, 'ALL')

    def only(frame, asset):
        return frame.loc[frame.index.get_level_values('asset') == asset, :]

    for asset, va in valid.groupby(level='asset'):
        predictions.loc[va.index, 'per_asset'] = fit(only(train, asset), va, only(inner_train, asset),
                                                    only(inner_valid, asset), 'per_asset', asset)
    predictions = predictions[['historical', 'per_asset', *PIPELINES]]
    return valid['y'], predictions, coverage, pd.DataFrame(
        choices, columns=['asset', 'model', 'inner_train', 'inner_validation', 'alpha']), pd.concat(coefs)


def run():
    summaries, detail, coverage, tuning, slices, coefficients = [], [], [], [], [], []
    for h in HORIZONS:
        panel = load_panel(h)
        obs, forecasts, bands = [], [], []
        for month in VALIDATION_MONTHS:
            start = pd.Timestamp(2021, month, 1)
            train, valid = split(panel, start, start + pd.offsets.MonthBegin(), h)
            y, pred, counts, settings, coefs = evaluate_fold(train, valid, h)
            for asset, group in pred.groupby(level='asset'):
                detail.append(score(y.loc[group.index], group).reset_index().assign(
                    month=month, horizon=h, asset=str(asset)))
            coverage.append(counts.reset_index().assign(month=month, horizon=h))
            tuning.append(settings.assign(month=month, horizon=h))
            coefficients.append(coefs.assign(month=month, horizon=h))
            obs.append(y)
            forecasts.append(pred)
            bands.append(evaluation_bands(train, valid, pred.index))
            print(f'H={h:2}, month={month}: scored {len(y):,} rows', flush=True)
        targets, predictions, labels = pd.concat(obs), pd.concat(forecasts), pd.concat(bands)
        summaries.append(score(targets, predictions).reset_index().assign(horizon=h))
        for dimension in ('session', 'market_rv'):
            for band, group in predictions.groupby(labels[dimension]):
                slices.append(score(targets.loc[group.index], group).reset_index().assign(
                    horizon=h, dimension=dimension, band=str(band)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tables, keys in [('fold_asset_scores', detail, ['month', 'horizon', 'asset', 'model']),
                               ('coverage', coverage, ['month', 'horizon', 'asset']),
                               ('alphas', tuning, ['month', 'horizon', 'asset', 'model']),
                               ('coefficients', coefficients, ['month', 'horizon', 'model', 'asset', 'feature']),
                               ('slices', slices, ['horizon', 'dimension', 'band', 'model']),
                               ('summary', summaries, ['horizon', 'model'])]:
        pd.concat(tables).set_index(keys).sort_index().to_csv(OUT / f'{name}.csv')


if __name__ == '__main__':
    run()
