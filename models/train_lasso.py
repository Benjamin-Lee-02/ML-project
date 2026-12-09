"""Lasso comparison using the shared Ridge design and paired volatility evaluation.

Place in models/ beside train_ridge.py, validation.py and scoring.py.
Default: development only (March-June). Optional --final-july: separate July test.
Lasso objective: ||y - b0 - Xb||^2/(2n) + alpha*||b||_1.
Alpha search and full-month inner tuning follow pooled_lasso.ipynb.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, lasso_path

import validation as val
import train_ridge as ridge
from scoring import score

ROOT = val.ROOT
OUT = ROOT / 'models/results/lasso'
HORIZONS = val.HORIZONS
PIPELINES = ridge.PIPELINES
N_ALPHAS = 30
ALPHA_RATIO = 1e-4
MAX_ITER = 10_000
TOL = 1e-4
FALLBACK_ALPHA = 1e-3

# Identical source predictors, volume profile, and sample eligibility to Ridge.
load_panel = ridge.load_panel
prepare = ridge.prepare


class LassoDesign(ridge.Ridge):
    """Reuse Ridge's design, asset normalization and training-only preprocessing.

    The overridden fit only estimates preprocessing; it does not fit a Ridge model.
    """
    def fit(self, train):
        x = self._features(train.drop(columns='y'), fit=True)
        self.lower, self.upper = x.quantile(ridge.CLIP[0]), x.quantile(ridge.CLIP[1])
        clipped = x.clip(self.lower, self.upper, axis=1)
        self.median = clipped.median().fillna(0.0)
        self.flagged = [c for c in x.columns if x[c].isna().any() and x[c].notna().any()]
        flags = clipped[self.flagged].isna().astype(float).add_prefix('missing_')
        raw = pd.concat([clipped.fillna(self.median), flags], axis=1)
        self.columns = list(raw.columns)
        values = raw.to_numpy(dtype=np.float64)
        self.mean = values.mean(axis=0)
        std = values.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, frame):
        x = self._features(frame.drop(columns='y', errors='ignore'), fit=False)
        return np.asarray(self._matrix(x), dtype=np.float64)


def alpha_grid(a_max, ratio=ALPHA_RATIO):
    # Same log spacing as the notebook, including its one-time two-decade extension.
    n = int(round((N_ALPHAS - 1) * np.log10(1 / ratio) / np.log10(1 / ALPHA_RATIO))) + 1
    return a_max * np.logspace(0, np.log10(ratio), n)


def choose_alpha(train, valid, pipeline):
    """Fit preprocessing on initial training; select alpha using tuning month only."""
    if len(train) < 100 or len(valid) < 20:
        return FALLBACK_ALPHA, {'alpha_max': np.nan, 'alpha_ratio': np.nan,
                                'tune_rmse': np.nan, 'grid_min_ratio': np.nan,
                                'on_boundary': False, 'path_warnings': 0,
                                'selection': 'sparse_fallback'}, pd.DataFrame()
    pre = LassoDesign(pipeline).fit(train)
    z = np.asfortranarray(pre.transform(train))
    zv = pre.transform(valid)
    y = train['y'].to_numpy(dtype=np.float64)
    yc = y - y.mean()
    yv = valid['y'].to_numpy(dtype=np.float64)
    a_max = float(np.max(np.abs(z.T @ yc)) / len(y))
    if not np.isfinite(a_max):
        raise ValueError('Nonfinite alpha_max')
    if a_max <= np.finfo(float).eps:
        return FALLBACK_ALPHA, {'alpha_max': a_max, 'alpha_ratio': np.nan,
                                'tune_rmse': float(np.sqrt(np.mean((yv-y.mean())**2))),
                                'grid_min_ratio': np.nan, 'on_boundary': False,
                                'path_warnings': 0, 'selection': 'constant_signal'}, pd.DataFrame()
    # One Gram matrix per path, double precision; no repeated preprocessing.
    gram = np.ascontiguousarray(z.T @ z)
    xy = z.T @ yc
    all_curves = []
    n_warn = 0
    for ratio in (ALPHA_RATIO, ALPHA_RATIO / 100):
        grid = alpha_grid(a_max, ratio)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            alphas, coefs, _ = lasso_path(z, yc, alphas=grid, precompute=gram,
                                         Xy=xy, max_iter=MAX_ITER, tol=TOL)
        n_warn += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        # Evaluate one candidate at a time to avoid an n_tune x n_alpha allocation.
        rmse = [float(np.sqrt(np.mean((zv @ b + y.mean() - yv)**2))) for b in coefs.T]
        curve = pd.DataFrame({'k': np.arange(len(alphas)), 'alpha': alphas,
                              'alpha_ratio': alphas/a_max, 'tune_rmse': rmse,
                              'n_features': np.count_nonzero(coefs, axis=0),
                              'grid_min_ratio': ratio})
        all_curves.append(curve)
        k = int(np.argmin(rmse))
        if k != len(alphas)-1 or ratio != ALPHA_RATIO:
            break
    return float(alphas[k]), {'alpha_max': a_max, 'alpha_ratio': float(alphas[k]/a_max),
                             'tune_rmse': rmse[k], 'grid_min_ratio': ratio,
                             'on_boundary': k == len(alphas)-1, 'path_warnings': n_warn,
                             'selection': 'inner_rmse'}, pd.concat(all_curves, ignore_index=True)


def evaluate_fold(raw_train, raw_valid, h, return_curves=False):
    """Same 5-item return contract as Ridge; optional sixth tuning-curves table."""
    train, valid, coverage = prepare(raw_train, raw_valid)
    if valid.empty:
        raise ValueError('No eligible validation observations')
    # Notebook's last full training month is the inner tuning month.
    last_day = raw_train.index.get_level_values('time').max()
    tune_start = last_day.to_period('M').start_time
    tune_end = tune_start + pd.offsets.MonthBegin()
    a, b = val.split(raw_train, tune_start, tune_end, h)
    inner_train, inner_valid, _ = prepare(a, b)
    predictions = val.historical_forecast(valid)
    choices, coefs, curves = [], [], []

    def fit(tr, va, it, iv, pipeline, asset):
        alpha, info, curve = choose_alpha(it, iv, pipeline)
        pre = LassoDesign(pipeline).fit(tr)
        z = np.asfortranarray(pre.transform(tr))
        y = tr['y'].to_numpy(dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model = Lasso(alpha=alpha, precompute=True, max_iter=MAX_ITER, tol=TOL,
                          fit_intercept=True).fit(z, y)
        refit_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        choices.append({'asset': asset, 'model': pipeline, 'inner_train': len(it),
                        'inner_validation': len(iv), 'alpha': alpha, **info,
                        'n_features': int(np.count_nonzero(model.coef_)),
                        'n_columns': len(model.coef_), 'refit_warnings': refit_warn,
                        'refit_rows': len(tr), 'eval_rows': len(va)})
        coefs.append(pd.DataFrame({'feature': pre.columns, 'coefficient': model.coef_,
                                   'asset': asset, 'model': pipeline, 'alpha': alpha,
                                   'intercept': model.intercept_}))
        if not curve.empty:
            curves.append(curve.assign(asset=asset, model=pipeline))
        if info['path_warnings'] or refit_warn:
            print(f'  convergence warnings: {pipeline}/{asset}: path={info["path_warnings"]}, refit={refit_warn}', flush=True)
        return model.predict(pre.transform(va))

    for name in PIPELINES:
        predictions[name] = fit(train, valid, inner_train, inner_valid, name, 'ALL')

    def only(frame, asset):
        return frame.loc[frame.index.get_level_values('asset') == asset, :]

    for asset, va in valid.groupby(level='asset'):
        predictions.loc[va.index, 'per_asset'] = fit(only(train, asset), va,
            only(inner_train, asset), only(inner_valid, asset), 'per_asset', asset)
    predictions = predictions[['historical', 'per_asset', *PIPELINES]]
    result = (valid['y'], predictions, coverage, pd.DataFrame(choices), pd.concat(coefs, ignore_index=True))
    if return_curves:
        return (*result, pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())
    return result


def run(final_july=False):
    """Write compatible CSVs plus per-fold raw predictions; July isolated from dev."""
    old_end = val.END
    val.END = pd.Timestamp('2021-08-01' if final_july else '2021-07-01')
    out = OUT / 'final_july' if final_july else OUT
    months = (7,) if final_july else (3, 4, 5, 6)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'predictions').mkdir(exist_ok=True)
    summaries, detail, coverage, tuning, slices, coefficients, curves = [], [], [], [], [], [], []
    try:
        for h in HORIZONS:
            panel = load_panel(h)
            obs, forecasts, bands = [], [], []
            for month in months:
                t0 = time.perf_counter()
                start = pd.Timestamp(2021, month, 1)
                train, valid = val.split(panel, start, start + pd.offsets.MonthBegin(), h)
                y, pred, counts, settings, coefs, path = evaluate_fold(train, valid, h, return_curves=True)
                labels = val.evaluation_bands(train, valid, pred.index)
                for asset, group in pred.groupby(level='asset'):
                    detail.append(score(y.loc[group.index], group).reset_index().assign(
                        month=month, horizon=h, asset=str(asset)))
                coverage.append(counts.reset_index().assign(month=month, horizon=h))
                tuning.append(settings.assign(month=month, horizon=h))
                coefficients.append(coefs.assign(month=month, horizon=h))
                if not path.empty:
                    curves.append(path.assign(month=month, horizon=h))
                obs.append(y); forecasts.append(pred); bands.append(labels)
                pred.assign(actual=y).join(labels).to_parquet(
                    out / 'predictions' / f'h{h}_month{month}.parquet', compression='zstd')
                print(f'H={h:2}, month={month}: scored {len(y):,} rows [{time.perf_counter()-t0:.1f}s]', flush=True)
            targets, predictions, labels = pd.concat(obs), pd.concat(forecasts), pd.concat(bands)
            summaries.append(score(targets, predictions).reset_index().assign(horizon=h))
            for dimension in ('session', 'market_rv'):
                for band, group in predictions.groupby(labels[dimension]):
                    slices.append(score(targets.loc[group.index], group).reset_index().assign(
                        horizon=h, dimension=dimension, band=str(band)))
        for name, tables, keys in [
            ('fold_asset_scores', detail, ['month', 'horizon', 'asset', 'model']),
            ('coverage', coverage, ['month', 'horizon', 'asset']),
            ('alphas', tuning, ['month', 'horizon', 'asset', 'model']),
            ('coefficients', coefficients, ['month', 'horizon', 'model', 'asset', 'feature']),
            ('slices', slices, ['horizon', 'dimension', 'band', 'model']),
            ('summary', summaries, ['horizon', 'model'])]:
            pd.concat(tables).set_index(keys).sort_index().to_csv(out / f'{name}.csv')
        if curves:
            pd.concat(curves, ignore_index=True).sort_values(
                ['horizon', 'month', 'model', 'asset', 'grid_min_ratio', 'k']).to_csv(out / 'tuning_curves.csv', index=False)
    finally:
        val.END = old_end


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-july', action='store_true', help='Run July only, saving results separately.')
    run(final_july=parser.parse_args().final_july)
