"""Development-only XGBoost comparison for §5.3 of intraday_project.pdf."""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from scoring import EPS, score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'models/results'
HORIZONS = (5, 15, 30)
END = pd.Timestamp('2021-07-01')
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


def read_dev(path):
    return pd.read_parquet(ROOT / path, filters=[('time', '>=', pd.Timestamp('2021-01-01')),
                                                 ('time', '<', END)])


def completed_peers(wide):
    # First trades of different assets in the same minute need not arrive in order.
    return wide.groupby(wide.index.normalize()).shift(1)


def load_panel(h):
    target = read_dev('targets/forward_log_l2.parquet')[h]
    if not (target.index.is_unique and target.index.is_monotonic_increasing
            and target.columns.is_unique and target.index.max() < END):
        raise ValueError('Invalid development target grid')
    index = pd.MultiIndex.from_product([target.index, target.columns], names=['time', 'asset'])
    panel = pd.DataFrame({'y': target.to_numpy().ravel()}, index=index)

    def add(name, wide):
        if (not wide.index.equals(target.index) or not wide.columns.is_unique
                or set(wide.columns) != set(target.columns)):
            raise ValueError(f'{name}: timestamps or ticker keys do not match target')
        # Preserve the historical baseline at source precision, even near zero.
        panel[name] = wide.reindex(columns=target.columns).to_numpy(
            dtype='float64' if name == 'l2' else 'float32').ravel()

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


def split(panel: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, h: int):
    time = pd.DatetimeIndex(panel.index.get_level_values('time'))
    train = panel.loc[time + pd.Timedelta(minutes=h) < start, :]
    valid = panel.loc[(time >= start) & (time < end), :]
    return train, valid


def prepare(train: pd.DataFrame, valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a fold's training-only volume profile and a comparable validation cohort."""
    keys = ['asset', 'minutes_since_open']
    profile = train.groupby(keys)['volume'].agg(['mean', 'std', 'count'])
    scale = profile['std'].where((profile['count'] >= 10) & (profile['std'] > 0))

    # Training already has past-days-only z-scores. Freeze the reference for held-out rows.
    tr = train.dropna(subset=['y', 'l2'])
    va = valid.dropna(subset=['y', 'l2'])
    lookup = pd.MultiIndex.from_arrays([va.index.get_level_values('asset'),
                                        va['minutes_since_open']], names=keys)
    centered = va['volume'].to_numpy() - profile['mean'].reindex(lookup).to_numpy()
    va = va.assign(standardized_volume=centered / scale.reindex(lookup).to_numpy())
    seen = tr.index.unique('asset')
    paired = va.loc[va.index.get_level_values('asset').isin(seen), :]
    coverage = pd.concat({
        'train_rows': tr.groupby(level='asset').size(),
        'target_rows': valid['y'].groupby(level='asset').count(),
        'with_baseline': va.groupby(level='asset').size(),
        'scored_rows': paired.groupby(level='asset').size(),
    }, axis=1).fillna(0).astype(int)
    return tr, paired, coverage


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
    predictions = pd.DataFrame({'historical': np.log(valid['l2'] + EPS)}, index=valid.index)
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


def evaluation_bands(train, valid, index) -> pd.DataFrame:
    # One value per market minute (not per eligible row); never use forward targets for regimes.
    def market_rv(panel):
        market = panel['l2'].groupby(level='time').mean()
        return market.groupby(market.index.normalize()).shift(1)

    lo, hi = market_rv(train).quantile([1 / 3, 2 / 3])
    market = market_rv(valid).reindex(index.get_level_values('time')).to_numpy()
    minute = valid.loc[index, 'minutes_since_open'].to_numpy()
    return pd.DataFrame({
        'session': np.select([minute < 60, minute < 330], ['first_hour', 'middle'], 'last_hour'),
        'market_rv': np.select([np.isnan(market) | pd.isna(lo) | pd.isna(hi), market <= lo, market <= hi],
                               ['unknown', 'low', 'middle'], 'high'),
    }, index=index)


def run():
    summaries, detail, coverage, tuning, slices = [], [], [], [], []
    for h in HORIZONS:
        panel = load_panel(h)
        obs: list[pd.Series] = []
        forecasts: list[pd.DataFrame] = []
        bands: list[pd.DataFrame] = []
        for month in range(3, 7):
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
    OUT.mkdir(exist_ok=True)
    for name, tables, keys in [('fold_asset_scores', detail, ['month', 'horizon', 'asset', 'model']),
                               ('coverage', coverage, ['month', 'horizon', 'asset']),
                               ('rounds', tuning, ['month', 'horizon', 'asset', 'model']),
                               ('slices', slices, ['horizon', 'dimension', 'band', 'model']),
                               ('summary', summaries, ['horizon', 'model'])]:
        pd.concat(tables).set_index(keys).sort_index().to_csv(OUT / f'{name}.csv')


if __name__ == '__main__':
    run()
