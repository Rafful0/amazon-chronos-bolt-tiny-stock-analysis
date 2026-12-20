"""Prevê o preço de um ativo com o Chronos-Bolt-Tiny e mostra o quanto ele acertou no passado.

    python forecast.py AAPL                 30 pregões à frente
    python forecast.py BTC-USD --dias 14    qualquer ticker do Yahoo Finance (ações, cripto, índices)
    python forecast.py PETR4.SA --grafico   abre um gráfico com o histórico e a faixa prevista
"""

import argparse
import sys
from datetime import date

from data import UpstreamError, fetch_closes
from model import HORIZON, forecast

CHART_DAYS = 180  # histórico mostrado no gráfico


def trades_every_day(dates):
    """Cripto negocia no fim de semana; ações não. Decide pelo próprio histórico."""
    return any(date.fromisoformat(d).weekday() >= 5 for d in dates[-30:])


def report(ticker, dates, values, currency, result, days):
    f, bt = result["forecast"], result["backtest"]
    i = days - 1
    last, mid = values[-1], f["p50"][i]
    unit = "dias" if trades_every_day(dates) else "pregões"
    return "\n".join([
        f"{ticker}: último fechamento em {dates[-1]}: {last:,.2f} {currency}",
        f"Previsão para {days} {unit} ({f['dates'][i]}):",
        f"  mediana     {mid:,.2f} ({mid / last - 1:+.1%})",
        f"  faixa 80%   {f['p10'][i]:,.2f} a {f['p90'][i]:,.2f}",
        f"Backtest ({bt['windows']} janelas de {bt['horizon']} dias): erro médio de {bt['mape']:.1%}"
        f" contra {bt['naive_mape']:.1%} de quem só repete o último preço",
    ])


def chart(ticker, dates, values, currency, result, days):
    import matplotlib.pyplot as plt  # só quem pede o gráfico precisa do matplotlib

    f = result["forecast"]
    past = [date.fromisoformat(d) for d in dates[-CHART_DAYS:]]
    future = [date.fromisoformat(d) for d in f["dates"][:days]]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(past, values[-CHART_DAYS:], color="#1e1611", label="Fechamento")
    ax.plot(future, f["p50"][:days], color="#d97757", label="Mediana prevista")
    ax.fill_between(future, f["p10"][:days], f["p90"][:days], color="#d97757", alpha=0.22, label="Faixa de 80%")
    ax.set_title(f"{ticker}: previsão para {days} períodos")
    ax.set_ylabel(currency)
    ax.legend()
    fig.autofmt_xdate()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ticker", help="ticker do Yahoo Finance, por exemplo AAPL, BTC-USD, PETR4.SA")
    parser.add_argument("--dias", type=int, default=30, help=f"quantos períodos à frente (1 a {HORIZON})")
    parser.add_argument("--grafico", action="store_true", help="mostra um gráfico (precisa do matplotlib)")
    args = parser.parse_args()
    if not 1 <= args.dias <= HORIZON:
        parser.error(f"--dias precisa estar entre 1 e {HORIZON}")

    ticker = args.ticker.upper()
    try:
        dates, values, currency = fetch_closes(ticker)
    except UpstreamError as error:
        sys.exit(f"Não consegui baixar os preços de {ticker}: {error}")
    result = forecast(dates, values, every_day=trades_every_day(dates))
    print(report(ticker, dates, values, currency, result, args.dias))
    if args.grafico:
        chart(ticker, dates, values, currency, result, args.dias)


if __name__ == "__main__":
    main()
