# Intraday Market Data

## Data Structure

The data is organized into three Parquet files:

- `trade.parquet`: Executed transactions
- `bid.parquet`: Buy quotes
- `ask.parquet`: Sell quotes

Each file contains:
- 17 tickers
- 60,450 timestamps
- 119 columns (17 tickers × 7 variables)
- One-minute bars during regular trading hours (09:30–15:59 ET)
- Identical datetime indexes across all three files

Columns use a MultiIndex:
- Level 0: Ticker
- Level 1: open, close, high, low, value, volume, num_ticks

Missing observations are preserved as NaN.
No forward filling or feature engineering has been performed.

## Loading Data

```python
import pandas as pd
import numpy as np

trade = pd.read_parquet("trade.parquet")
bid = pd.read_parquet("bid.parquet")
ask = pd.read_parquet("ask.parquet")
```

## Accessing Data

### All trade data for a specific ticker

```python
trade["ABR"]
```

### Specific ticker and variable

```python
trade["ABR"]["close"]
bid["TSLA"]["volume"]
ask["NVDA"]["num_ticks"]
```

### Specific variable across all tickers

```python
trade.xs("close", axis=1, level=1)
```

### Specific date

```python
trade.loc["2021-06-01"]
```

### Specific date range

```python
trade.loc["2021-06-01":"2021-06-30"]
```

### Available tickers

```python
trade.columns.get_level_values(0).unique()
```

## Data Quality

- No duplicate timestamps.
- All three Parquet files share identical timestamps.
- Observation periods vary by ticker.
- TGP and USX have substantial missing trade observations
  (61.15% and 45.38%, respectively)

- NIO has 2 instances of where ask price is lower than bid price
