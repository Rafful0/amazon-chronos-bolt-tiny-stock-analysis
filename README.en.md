# Price forecast

[Português](README.md)

Forecasts stock and crypto prices up to 64 days ahead with **Chronos-Bolt-Tiny**, a pretrained time-series model from Amazon. Along with the forecast, it shows an uncertainty band and how wrong the model was in the past, compared with the simplest possible guess.

The model was exported to ONNX with 8-bit weights (9 MB), so it runs with `onnxruntime` alone, with no PyTorch and no GPU.

> A study project. **Not investment advice**: time-series models cannot foresee news, earnings or crises.

## Running it

Requires Python 3.10 or newer and an internet connection, since prices come from Yahoo Finance.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

```bash
python forecast.py AAPL                 # 30 trading days ahead
python forecast.py BTC-USD --dias 14    # any Yahoo ticker: stocks, crypto, indices
python forecast.py PETR4.SA --grafico   # opens a chart with history and the forecast band
```

The output is in Portuguese. For example:

```
AAPL: último fechamento em 2026-12-18: 337.76 USD
Previsão para 30 pregões (2027-01-29):
  mediana     343.82 (+1.8%)
  faixa 80%   313.21 a 370.53
Backtest (6 janelas de 30 dias): erro médio de 3.5% contra 4.8% de quem só repete o último preço
```

## How it works

1. **Data** (`data.py`): downloads 10 years of daily closes from Yahoo Finance's chart endpoint, which needs no key.
2. **Forecast** (`model.py`): the model takes the last 1,024 closes. A shorter series is left-padded with `NaN`, which the model ignores. It returns 9 quantiles (10% to 90%) for the next 64 steps; the median is the central forecast.
3. **Backtest**: the model also forecasts 6 past 30-day windows whose real prices are already known. Its average error on them is compared with repeating the last price. That naive guess is hard to beat, and the backtest shows it honestly when the model does not beat it.
4. **Band calibration**: the model's 10–90% band does not always cover 80% of real prices. Using the backtest, it is stretched or shrunk until it covered 80% in the past (simple conformal calibration, clamped between 0.5× and 4×).

For crypto, future dates count every day; for stocks, only weekdays. The script decides from the history, by checking whether the asset trades on weekends. Holidays are not skipped.

## Re-exporting the model

```bash
pip install -r requirements-export.txt
python export.py
```

The script downloads `amazon/chronos-bolt-tiny` from Hugging Face and works around two operations the ONNX exporter does not support (`nanmean` and `unfold`). It then quantizes the weights to 8 bits and checks that the difference from the original PyTorch model stays under 2%.

## Tests

```bash
python -m unittest      # uses synthetic prices, no internet
```

## Layout

| File | What it does |
|---|---|
| `forecast.py` | Command line: forecast, backtest and chart |
| `data.py` | Downloads prices from Yahoo Finance |
| `model.py` | ONNX forecast, backtest and band calibration |
| `export.py` | Exports Chronos-Bolt-Tiny to 8-bit ONNX |
| `model/chronos-bolt-tiny-int8.onnx` | Exported model |
| `test_forecast.py` | Tests |

## Credits

- [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-tiny) by Amazon, under the Apache-2.0 license.
- Yahoo Finance's chart endpoint is not an official API and may change without notice.
