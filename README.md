# Previsão de preços

[English](README.en.md)

Prevê o preço de ações e criptomoedas para até 64 dias à frente com o **Chronos-Bolt-Tiny**, um modelo pré-treinado da Amazon para séries temporais. Além da previsão, mostra uma faixa de incerteza e quanto o modelo errou no passado, comparado com o palpite mais simples possível.

O modelo foi exportado para ONNX com pesos em 8 bits (9 MB). Por isso roda só com `onnxruntime`, sem PyTorch e sem GPU.

> Projeto de estudo. **Não é recomendação de investimento**: modelos de séries temporais não preveem notícias, balanços nem crises.

## Como rodar

Precisa do Python 3.10 ou mais novo e de internet, porque os preços vêm do Yahoo Finance.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

```bash
python forecast.py AAPL                 # 30 pregões à frente
python forecast.py BTC-USD --dias 14    # qualquer ticker do Yahoo: ações, cripto, índices
python forecast.py PETR4.SA --grafico   # abre um gráfico com o histórico e a faixa prevista
```

Exemplo de saída:

```
AAPL: último fechamento em 2026-12-18: 337.76 USD
Previsão para 30 pregões (2027-01-29):
  mediana     343.82 (+1.8%)
  faixa 80%   313.21 a 370.53
Backtest (6 janelas de 30 dias): erro médio de 3.5% contra 4.8% de quem só repete o último preço
```

## Como funciona

1. **Dados** (`data.py`): baixa os fechamentos diários dos últimos 10 anos pelo endpoint de gráficos do Yahoo Finance, que não precisa de chave.
2. **Previsão** (`model.py`): o modelo recebe os últimos 1.024 fechamentos. Uma série mais curta é completada com `NaN` à esquerda, que o modelo ignora. Ele devolve 9 quantis (10% a 90%) para os próximos 64 passos. A mediana é a previsão central.
3. **Backtest**: o modelo também prevê 6 janelas de 30 dias do passado, cujo preço real já é conhecido. O erro médio dessas previsões é comparado com o de repetir o último preço. Esse palpite ingênuo é difícil de bater, e o backtest mostra com honestidade quando o modelo não bate.
4. **Calibração da faixa**: a faixa de 10% a 90% do modelo nem sempre cobre 80% dos preços reais. Com o backtest, ela é esticada ou encolhida até cobrir 80% no passado (calibração conformal simples, limitada entre 0,5× e 4×).

Para cripto, as datas futuras contam todos os dias. Para ações, só dias úteis. O script decide pelo histórico, olhando se o ativo negocia no fim de semana. Feriados não são descontados.

## Exportar o modelo de novo

```bash
pip install -r requirements-export.txt
python export.py
```

O script baixa o `amazon/chronos-bolt-tiny` do Hugging Face e contorna duas operações que o exportador ONNX não suporta (`nanmean` e `unfold`). Depois, quantiza os pesos para 8 bits e confere se a diferença para o modelo original em PyTorch fica abaixo de 2%.

## Testes

```bash
python -m unittest      # usa preços sintéticos, sem internet
```

## Estrutura

| Arquivo | O que faz |
|---|---|
| `forecast.py` | Linha de comando: previsão, backtest e gráfico |
| `data.py` | Download dos preços no Yahoo Finance |
| `model.py` | Previsão com ONNX, backtest e calibração da faixa |
| `export.py` | Exportação do Chronos-Bolt-Tiny para ONNX em 8 bits |
| `model/chronos-bolt-tiny-int8.onnx` | Modelo exportado |
| `test_forecast.py` | Testes |

## Créditos

- [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-tiny), da Amazon, sob a licença Apache-2.0.
- O endpoint de gráficos do Yahoo Finance não é uma API oficial e pode mudar sem aviso.
