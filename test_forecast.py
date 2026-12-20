"""python -m unittest   (não usa a internet: os preços são sintéticos)"""

import unittest

import numpy as np

from forecast import report, trades_every_day
from model import HORIZON, band_scale, forecast, next_dates


def fake_series(n=900, seed=0, every_day=False):
    rng = np.random.default_rng(seed)
    values = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    return next_dates("2023-01-02", n, every_day=every_day), values.tolist()


class ForecastTests(unittest.TestCase):
    def test_forecast_shape(self):
        dates, values = fake_series()
        result = forecast(dates, values, every_day=False)
        f = result["forecast"]
        self.assertEqual(len(f["dates"]), HORIZON)
        self.assertTrue(all(lo <= mid <= hi for lo, mid, hi in zip(f["p10"], f["p50"], f["p90"])))
        # a previsão começa perto do último preço e depois da última data
        self.assertLess(abs(f["p50"][0] / values[-1] - 1), 0.1)
        self.assertGreater(f["dates"][0], dates[-1])
        bt = result["backtest"]
        self.assertTrue(0 <= bt["coverage"] <= 1 and 0.5 <= bt["scale"] <= 4)
        self.assertIn("faixa 80%", report("TESTE", dates, values, "USD", result, 30))


class HelperTests(unittest.TestCase):
    def test_band_scale_widens_a_too_narrow_band(self):
        med = np.zeros(100)
        actual = np.linspace(-2, 2, 100)  # preços reais vão até 2 meias-faixas do centro
        self.assertGreater(band_scale(med, med - 1, med + 1, actual), 1.4)
        self.assertLess(band_scale(med, med - 10, med + 10, actual), 1)

    def test_next_dates_skips_weekends_for_stocks(self):
        self.assertEqual(next_dates("2026-12-18", 2, every_day=False), ["2026-12-21", "2026-12-22"])  # sex -> seg
        self.assertEqual(next_dates("2026-12-18", 2, every_day=True), ["2026-12-19", "2026-12-20"])

    def test_detects_crypto_by_weekend_trading(self):
        self.assertFalse(trades_every_day(fake_series(60)[0]))
        self.assertTrue(trades_every_day(fake_series(60, every_day=True)[0]))


if __name__ == "__main__":
    unittest.main()
