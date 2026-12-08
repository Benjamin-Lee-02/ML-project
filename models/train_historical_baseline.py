"""Score the historical-volatility forecast for Section 5.1 of intraday_project.pdf."""
import numpy as np
import pandas as pd

from scoring import score
from validation import (HORIZONS, ROOT, VALIDATION_MONTHS, aligned_values,
                        evaluation_bands, historical_forecast, paired_cohort,
                        read_dev, split, target_panel)

OUT = ROOT / 'models/results/historical_baseline'


def run():
    past_rv = read_dev('features/price_volatility/l2.parquet')
    calendar = read_dev('features/calendar_cross_asset/calendar.parquet')
    summaries, detail, coverage, slices = [], [], [], []

    for h in HORIZONS:
        target, panel = target_panel(h)
        panel['l2'] = aligned_values(target, past_rv[h], 'l2', 'float64')
        if (panel['l2'] < 0).any():
            raise ValueError('Negative historical volatility')
        if not calendar.index.equals(target.index):
            raise ValueError('Calendar timestamps do not match target')
        panel['minutes_since_open'] = np.repeat(calendar['minutes_since_open'].to_numpy(),
                                                len(target.columns))
        panel = panel.replace([np.inf, -np.inf], np.nan)

        observations, forecasts, bands = [], [], []
        for month in VALIDATION_MONTHS:
            start = pd.Timestamp(2021, month, 1)
            train, valid = split(panel, start, start + pd.offsets.MonthBegin(), h)
            _, paired, counts = paired_cohort(train, valid)
            y = paired['y']
            prediction = historical_forecast(paired)

            for asset, group in prediction.groupby(level='asset'):
                detail.append(score(y.loc[group.index], group).reset_index().assign(
                    month=month, horizon=h, asset=str(asset)))
            coverage.append(counts.reset_index().assign(month=month, horizon=h))
            observations.append(y)
            forecasts.append(prediction)
            bands.append(evaluation_bands(train, valid, prediction.index))
            print(f'H={h:2}, month={month}: scored {len(y):,} rows', flush=True)

        y, predictions, labels = pd.concat(observations), pd.concat(forecasts), pd.concat(bands)
        summaries.append(score(y, predictions).reset_index().assign(horizon=h))
        for dimension in ('session', 'market_rv'):
            for band, group in predictions.groupby(labels[dimension]):
                slices.append(score(y.loc[group.index], group).reset_index().assign(
                    horizon=h, dimension=dimension, band=str(band)))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, tables, keys in [('summary', summaries, ['horizon', 'model']),
                               ('fold_asset_scores', detail, ['month', 'horizon', 'asset', 'model']),
                               ('coverage', coverage, ['month', 'horizon', 'asset']),
                               ('slices', slices, ['horizon', 'dimension', 'band', 'model'])]:
        pd.concat(tables).set_index(keys).sort_index().to_csv(OUT / f'{name}.csv')


if __name__ == '__main__':
    run()
