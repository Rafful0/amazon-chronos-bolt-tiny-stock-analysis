"""Preços diários de fechamento vindos do endpoint de gráficos do Yahoo Finance (sem chave)."""

import json
import math
import urllib.request
from datetime import datetime, timezone

# shortcut: endpoint não oficial do Yahoo, sem contrato de uso; trocar por uma API com chave
# (Twelve Data, Alpha Vantage…) se o projeto for usado comercialmente ou o endpoint mudar.
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=10y&interval=1d"


class UpstreamError(Exception):
    pass


def fetch_closes(ticker: str):
    """Devolve (datas 'AAAA-MM-DD', fechamentos, moeda), do mais antigo ao mais recente, sem dias vazios."""
    req = urllib.request.Request(URL.format(ticker=ticker), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as res:
            payload = json.load(res)
        result = payload["chart"]["result"][0]
        stamps = result["timestamp"]
        closes = result["indicators"]["quote"][0]["close"]
        offset = result["meta"].get("gmtoffset", 0)
        currency = result["meta"].get("currency", "USD")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise UpstreamError(f"could not load prices for {ticker}") from error

    dates, values = [], []
    for stamp, close in zip(stamps, closes):
        if isinstance(close, (int, float)) and math.isfinite(close) and close > 0:
            dates.append(datetime.fromtimestamp(stamp + offset, tz=timezone.utc).strftime("%Y-%m-%d"))
            values.append(float(close))
    if len(values) < 200:
        raise UpstreamError(f"not enough price history for {ticker}")
    return dates, values, currency
