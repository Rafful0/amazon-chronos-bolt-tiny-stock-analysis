"""Previsão com o Chronos-Bolt-Tiny (Amazon) exportado para ONNX por export.py."""

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_PATH = Path(__file__).resolve().parent / "model" / "chronos-bolt-tiny-int8.onnx"
CONTEXT = 1024  # entrada fixa do modelo exportado
HORIZON = 64  # passos que o modelo prevê de uma vez
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
LOW, MID, HIGH = 0, 4, 8  # índices de 10%, 50% e 90%
BACKTEST_WINDOWS = 6
BACKTEST_HORIZON = 30


@lru_cache(maxsize=1)
def session():
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def as_context(values):
    """Últimos CONTEXT preços; séries mais curtas recebem NaN à esquerda, que o modelo ignora."""
    tail = np.asarray(values[-CONTEXT:], dtype=np.float32)
    return np.pad(tail, (CONTEXT - len(tail), 0), constant_values=np.nan)


def band_scale(medians, lows, highs, actual):
    """Calibração conformal simples: quanto a faixa 10–90% precisa esticar (ou encolher) para cobrir 80%
    dos preços reais do backtest. O desvio é medido em unidades da meia-faixa do lado em que o preço caiu."""
    above = actual >= medians
    half = np.where(above, highs - medians, medians - lows)
    z = np.abs(actual - medians) / np.maximum(half, 1e-9)
    return float(np.clip(np.quantile(z, 0.8), 0.5, 4.0))


def next_dates(last: str, count: int, every_day: bool):
    """Datas futuras: todo dia para cripto; dias úteis para ações (feriados não são descontados)."""
    day = date.fromisoformat(last)
    out = []
    while len(out) < count:
        day += timedelta(days=1)
        if every_day or day.weekday() < 5:
            out.append(day.isoformat())
    return out


def forecast(dates, values, every_day: bool):
    values = np.asarray(values, dtype=float)
    n = len(values)
    h = BACKTEST_HORIZON

    # Um lote só: as janelas de backtest (cada uma termina h dias antes da seguinte) + a previsão de agora
    ends = [n - h * k for k in range(BACKTEST_WINDOWS, 0, -1)]
    batch = np.stack([as_context(values[:end]) for end in ends] + [as_context(values)])
    q = session().run(None, {"context": batch})[0].astype(float)  # [lote, 9, 64]

    past, now = q[:-1, :, :h], q[-1]
    actual = np.stack([values[end:end + h] for end in ends])
    last_seen = values[np.array(ends) - 1][:, None]  # previsão ingênua: repetir o último preço
    raw_cover = float(np.mean((actual >= past[:, LOW]) & (actual <= past[:, HIGH])))
    scale = band_scale(past[:, MID], past[:, LOW], past[:, HIGH], actual)

    mid = now[MID]
    low = mid - scale * (mid - now[LOW])
    high = mid + scale * (now[HIGH] - mid)
    return {
        "forecast": {
            "dates": next_dates(dates[-1], HORIZON, every_day),
            "p10": np.round(np.maximum(low, 0), 4).tolist(),
            "p50": np.round(mid, 4).tolist(),
            "p90": np.round(high, 4).tolist(),
        },
        "backtest": {
            "windows": BACKTEST_WINDOWS,
            "horizon": h,
            "mape": float(np.mean(np.abs(past[:, MID] - actual) / actual)),
            "naive_mape": float(np.mean(np.abs(last_seen - actual) / actual)),
            "coverage": raw_cover,
            "scale": scale,
        },
    }
