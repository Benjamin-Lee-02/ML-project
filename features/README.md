# Intraday Log Returns

## Data Structure

`log_returns.parquet` contains historical log returns calculated
using trade opening prices.

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Return horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as the original market data

Columns use a two-level MultiIndex:
- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Methodology

Log returns are calculated as:

$$r_{t,H} = \ln\left(\frac{P_t}{P_{t-H}}\right)$$

where P is the trade opening price and H is the return horizon.

- Returns are calculated independently within each trading day.
- Overnight returns are excluded.
- Missing starting or ending prices result in NaN.
- Missing intermediate prices do not invalidate a multi-minute return.
- No forward filling or imputation is performed.
- Returns are calculated using overlapping windows.

## Loading Data

```python
import pandas as pd
import numpy as np

log_returns = pd.read_parquet("log_returns.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
log_returns[15]
```

### Specific horizon and ticker

```python
log_returns[15]["TSLA"]
```

### All horizons for a specific ticker

```python
log_returns.xs("TSLA", axis=1, level="ticker")
```

### Specific date range

```python
log_returns.loc["2021-06-01":"2021-06-30"]
```

### Non-overlapping returns

Select a return horizon and starting offset in minutes
relative to 09:30.

```python
h = 30
offset = 0

minutes = (
    log_returns.index.hour * 60
    + log_returns.index.minute
    - 570
)

sample = log_returns[h][minutes % h == offset]
```

### Count available returns by sampling offset

```python
h = 30

counts = log_returns[h].notna().sum(axis=1)
results = counts.groupby(minutes % h).sum()

results
```

## Notes

This dataset contains historical returns, not forward targets
or realized volatility. Missing observations are preserved as NaN.

# Intraday Realized Volatility (L2 Norm)

## Data Structure

`l2.parquet` contains historical realized volatility calculated
as the L2 norm of one-minute log returns.

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as `log_returns.parquet`

Columns use a two-level MultiIndex:
- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Methodology

Realized volatility is calculated as:

$$RV_{t,H} = \sqrt{\sum_{j=0}^{H-1}r_{t-j,1}^{2}}$$

where H is the window length and r is the one-minute
log return calculated using trade opening prices.

For a one-minute horizon:

$$RV_{t,1} = |r_{t,1}|$$

- Volatility is calculated independently within each trading day.
- Windows crossing trading sessions are excluded.
- All H consecutive one-minute returns must be available.
- Missing returns within a window result in NaN.
- No forward filling or imputation is performed.
- Windows are overlapping.
- Volatility is not annualized or log-transformed.

## Loading Data

```python
import pandas as pd
import numpy as np

l2 = pd.read_parquet("l2.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
l2[15]
```

### Specific horizon and ticker

```python
l2[30]["TSLA"]
```

### All horizons for a specific ticker

```python
l2.xs("ABR", axis=1, level="ticker")
```

### Specific date range

```python
l2.loc["2021-06-01":"2021-06-30"]
```

### Count valid observations by ticker and horizon

```python
l2.count().unstack(level="horizon")
```

### Non-overlapping volatility windows

```python
h = 30
offset = 0

minutes = (
    l2.index.hour * 60
    + l2.index.minute
    - 570
)

sample = l2[h][minutes % h == offset]
```

## Notes

This dataset contains backward-looking realized volatility
for predictor construction, not forward prediction targets.

Unlike multi-minute log returns, realized volatility requires
all intermediate one-minute returns to exist. Consequently,
assets with sparse trading activity may have substantially
fewer valid observations at longer horizons.


# Intraday Rolling High-Low Range

## Data Structure

`hl_range.parquet` contains historical rolling high-low ranges
normalized by the current trade opening price.

- 17 tickers
- 60,450 timestamps
- 68 columns (4 horizons × 17 tickers)
- Horizons: 1, 5, 15, and 30 minutes
- Regular trading hours (09:30–15:59 ET)
- Same datetime index as the original market data

Columns use a two-level MultiIndex:
- Level 0: horizon (1, 5, 15, 30)
- Level 1: ticker

## Methodology

The relative rolling high-low range is calculated as:

$$Range_{t,H} =
\frac{\max_{1 \leq j \leq H}(High_{t-j}) -
\min_{1 \leq j \leq H}(Low_{t-j})}{Open_t}$$

where H is the rolling window length.

- High and low prices are obtained from `trade.parquet`.
- Only completed bars preceding the current minute are used.
- Current-minute highs and lows are excluded to prevent look-ahead bias.
- Ranges are normalized by the current opening price for cross-asset comparability.
- Rolling windows never cross trading sessions.
- All H high and low observations must be available.
- Missing observations or missing current opening prices result in NaN.
- No forward filling or imputation is performed.
- Windows are overlapping.

## Loading Data

```python
import pandas as pd
import numpy as np

hl_range = pd.read_parquet("hl_range.parquet")
```

## Accessing Data

### All tickers for a specific horizon

```python
hl_range[15]
```

### Specific horizon and ticker

```python
hl_range[30]["TSLA"]
```

### All horizons for a specific ticker

```python
hl_range.xs("ABR", axis=1, level="ticker")
```

### Specific date range

```python
hl_range.loc["2021-06-01":"2021-06-30"]
```

### Count valid observations by ticker and horizon

```python
hl_range.count().unstack(level="horizon")
```

### Non-overlapping windows

```python
h = 30
offset = 0

minutes = (
    hl_range.index.hour * 60
    + hl_range.index.minute
    - 570
)

sample = hl_range[h][minutes % h == offset]
```

## Interpretation

A value of 0.025 indicates that the difference between the
highest and lowest trade prices over the preceding window
is equivalent to 2.5% of the current opening price.

Unlike realized volatility, the rolling high-low range
measures price dispersion using the extreme prices within
a window rather than individual log returns.

## Notes

This dataset contains backward-looking predictors only.

The selected horizons and price normalization are implementation
choices made for consistency and comparability across assets.
