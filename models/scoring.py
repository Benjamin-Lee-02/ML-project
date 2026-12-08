"""Paired scores on log-volatility forecasts, never averages of fold metrics."""
import numpy as np
import pandas as pd

EPS = 1e-8


def score(y: pd.Series, pred: pd.DataFrame) -> pd.DataFrame:
    if not y.index.equals(pred.index):
        raise ValueError('Targets, predictions, and baseline must have identical row keys')
    if not y.index.is_unique or y.empty:
        raise ValueError('Expected one non-empty prediction per (time, asset)')
    p = pred.to_numpy(dtype=float)
    t = y.to_numpy(dtype=float)[:, None]
    if not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Missing or invalid observations in paired scores')
    errors = p - t
    sse = (errors**2).sum(axis=0)
    base = pred.columns.get_loc('historical')
    positive = p[:, base] > np.log(EPS)
    pos_sse = (errors[positive]**2).sum(axis=0)
    # Normalized QLIKE on variances; the common RV floor makes true/forecast zeros finite.
    def log_variance(log_rv):
        return 2 * np.log(np.maximum(np.exp(log_rv) - EPS, EPS))

    delta = log_variance(t) - log_variance(p)
    rho = pred.assign(actual=y).corr(method='spearman')['actual'].loc[pred.columns]
    return pd.DataFrame({
        'n': len(y), 'abs_error_sum': np.abs(errors).sum(axis=0), 'squared_error_sum': sse,
        'mae': np.abs(errors).mean(axis=0), 'rmse': np.sqrt(sse / len(y)),
        'r2_vs_historical': 1 - sse / sse[base] if sse[base] > 0 else np.nan,
        'qlike': (np.expm1(delta) - delta).mean(axis=0), 'spearman': rho,
        'n_positive_past': positive.sum(),
        'r2_positive_past': 1 - pos_sse / pos_sse[base] if pos_sse[base] > 0 else np.nan,
    }, index=pred.columns.rename('model'))
