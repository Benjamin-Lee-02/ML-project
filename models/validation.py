"""Development inputs and paired evaluation used by the volatility models."""
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import EPS

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (5, 15, 30)
END = pd.Timestamp('2021-07-01')
VALIDATION_MONTHS = range(3, END.month)


def read_dev(path):
    return pd.read_parquet(ROOT / path, filters=[('time', '>=', pd.Timestamp('2021-01-01')),
                                                 ('time', '<', END)])


def target_panel(h):
    target = read_dev('targets/forward_log_l2.parquet')[h]
    if not (target.index.is_unique and target.index.is_monotonic_increasing
            and target.columns.is_unique and target.index.max() < END):
        raise ValueError('Invalid development target grid')
    index = pd.MultiIndex.from_product([target.index, target.columns], names=['time', 'asset'])
    return target, pd.DataFrame({'y': target.to_numpy().ravel()}, index=index)


def aligned_values(target, wide, name, dtype):
    if (not wide.index.equals(target.index) or not wide.columns.is_unique
            or set(wide.columns) != set(target.columns)):
        raise ValueError(f'{name}: timestamps or ticker keys do not match target')
    return wide.reindex(columns=target.columns).to_numpy(dtype=dtype).ravel()


def split(panel: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, h: int):
    time = pd.DatetimeIndex(panel.index.get_level_values('time'))
    train = panel.loc[time + pd.Timedelta(minutes=h) < start, :]
    valid = panel.loc[(time >= start) & (time < end), :]
    return train, valid


def paired_cohort(train, valid):
    """Keep the same validation asset-minutes available to all model variants."""
    tr = train.dropna(subset=['y', 'l2'])
    va = valid.dropna(subset=['y', 'l2'])
    seen = tr.index.unique('asset')
    paired = va.loc[va.index.get_level_values('asset').isin(seen), :]
    coverage = pd.concat({
        'train_rows': tr.groupby(level='asset').size(),
        'target_rows': valid['y'].groupby(level='asset').count(),
        'with_baseline': va.groupby(level='asset').size(),
        'scored_rows': paired.groupby(level='asset').size(),
    }, axis=1).fillna(0).astype(int)
    return tr, paired, coverage


def historical_forecast(panel):
    return pd.DataFrame({'historical': np.log(panel['l2'] + EPS)}, index=panel.index)


def evaluation_bands(train, valid, index) -> pd.DataFrame:
    # Use one value per market minute and fit regime cutoffs on training rows.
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
