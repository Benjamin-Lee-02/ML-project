"""Development-only XGBoost comparison for §5.3 of intraday_project.pdf."""
import numpy as np
import pandas as pd
import xgboost as xgb

from scoring import score
from validation import (END, HORIZONS, ROOT, VALIDATION_MONTHS, aligned_values,
                        evaluation_bands, historical_forecast, paired_cohort,
                        read_dev, split, target_panel)

OUT = ROOT / 'models/results/xgboost'
ROUNDS = (40, 80, 160)
THREADS = 4
FAMILIES = {
    'price_volatility': ('l2', 'log_returns', 'rolling_range'),
    'trading_activity': ('volume', 'standardized_volume', 'num_ticks'),
    'quote_liquidity': ('relative_spread', 'spread_change', 'volume_imbalance'),
    'calendar_cross_asset': ('cross_asset_l2', 'cross_asset_returns'),
}
CALENDAR = ['minutes_since_open', 'day_of_week', 'time_sin', 'time_cos']
QUOTES = list(FAMILIES['quote_liquidity'])
NORMALIZE = ['l2', 'rolling_range', 'volume', 'num_ticks', 'relative_spread']


def completed_peers(wide):
    # First trades of different assets in the same minute need not arrive in order.
    return wide.groupby(wide.index.normalize()).shift(1)


def load_panel(h):
    target, panel = target_panel(h)

    def add(name, wide):
        # Preserve the historical baseline at source precision, even near zero.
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


def prepare(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a fold's training-only volume profile and a comparable validation cohort."""
    keys = ['asset', 'minutes_since_open']
    profile = train.groupby(keys)['volume'].agg(['mean', 'std', 'count'])
    scale = profile['std'].where((profile['count'] >= 10) & (profile['std'] > 0))

    # Training already has past-days-only z-scores. Freeze the reference for held-out rows.
    tr, paired, coverage = paired_cohort(train, valid)
    lookup = pd.MultiIndex.from_arrays([paired.index.get_level_values('asset'),
                                        paired['minutes_since_open']], names=keys)
    centered = paired['volume'].to_numpy() - profile['mean'].reindex(lookup).to_numpy()
    return tr, paired.assign(standardized_volume=centered / scale.reindex(lookup).to_numpy()), coverage


def normalized(train, valid):
    # Keep raw magnitudes (and shared calendar scale); add asset-relative signals.
    cols = [c for c in NORMALIZE if c in train]
    groups = train[cols].groupby(level='asset')
    mean, std = groups.mean(), groups.std()
    scale = std.where(std > 0)  # Unlearnable scale (single row, constant, all NaN).

    def transform(x):
        z = x[cols].sub(mean, level='asset').div(scale, level='asset').add_prefix('z_')
        asset = pd.Categorical(x.index.get_level_values('asset'), categories=mean.index)
        return pd.concat([x, z], axis=1).assign(asset=asset)
    return transform(train), transform(valid)


def fit_predict(train, valid_x, pipeline, lengths):
    x = train.drop(columns='y')
    if pipeline == 'pooled_no_quotes':
        x, valid_x = x.drop(columns=QUOTES), valid_x.drop(columns=QUOTES)
    if pipeline in ('pooled_asset_norm', 'pooled_no_quotes'):
        x, valid_x = normalized(x, valid_x)
    dx = xgb.DMatrix(x, label=train['y'], enable_categorical=True, nthread=THREADS)
    dv = xgb.DMatrix(valid_x, enable_categorical=True, nthread=THREADS)
    booster = xgb.train({'objective': 'reg:squarederror', 'tree_method': 'hist',
                         'max_depth': 4, 'max_bin': 64, 'eta': 0.08, 'seed': 42,
                         'nthread': THREADS}, dx, num_boost_round=max(lengths))
    return {n: booster.predict(dv, iteration_range=(0, n)) for n in lengths}


def choose_rounds(train, valid, pipeline):
    # With a sparse inner fold, do not pick a budget from a handful of observations.
    if len(train) < 100 or len(valid) < 20:
        return ROUNDS[0]
    pred = fit_predict(train, valid.drop(columns='y'), pipeline, ROUNDS)
    y = valid['y'].to_numpy()
    return min(ROUNDS, key=lambda n: np.mean((pred[n] - y)**2))


def evaluate_fold(raw_train, raw_valid, h) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    choices = []

    def fit(tr, va, it, iv, pipeline, asset):
        n = choose_rounds(it, iv, pipeline)
        choices.append((asset, pipeline, len(it), len(iv), n))
        return fit_predict(tr, va.drop(columns='y'), pipeline, (n,))[n]

    for name in ('pooled', 'pooled_asset_norm', 'pooled_no_quotes'):
        predictions[name] = fit(train, valid, inner_train, inner_valid, name, 'ALL')
    def only(frame, asset):
        return frame.loc[frame.index.get_level_values('asset') == asset, :]

    for asset, va in valid.groupby(level='asset'):
        predictions.loc[va.index, 'per_asset'] = fit(only(train, asset), va, only(inner_train, asset),
                                                    only(inner_valid, asset), 'per_asset', asset)
    return valid['y'], predictions, coverage, pd.DataFrame(
        choices, columns=['asset', 'model', 'inner_train', 'inner_validation', 'rounds'])


def run():
    summaries, detail, coverage, tuning, slices = [], [], [], [], []
    for h in HORIZONS:
        panel = load_panel(h)
        obs: list[pd.Series] = []
        forecasts: list[pd.DataFrame] = []
        bands: list[pd.DataFrame] = []
        for month in VALIDATION_MONTHS:
            start = pd.Timestamp(2021, month, 1)
            train, valid = split(panel, start, start + pd.offsets.MonthBegin(), h)
            y, pred, counts, settings = evaluate_fold(train, valid, h)
            for asset, group in pred.groupby(level='asset'):
                detail.append(score(y.loc[group.index], group).reset_index().assign(
                    month=month, horizon=h, asset=str(asset)))
            coverage.append(counts.reset_index().assign(month=month, horizon=h))
            tuning.append(settings.assign(month=month, horizon=h))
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
                               ('rounds', tuning, ['month', 'horizon', 'asset', 'model']),
                               ('slices', slices, ['horizon', 'dimension', 'band', 'model']),
                               ('summary', summaries, ['horizon', 'model'])]:
        pd.concat(tables).set_index(keys).sort_index().to_csv(OUT / f'{name}.csv')


if __name__ == '__main__':
    run()
