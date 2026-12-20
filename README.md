# Detecção de fraudes em transações

Trabalho acadêmico de Machine Learning: um modelo que estima a probabilidade de uma transação de cartão ser fraude, uma API em Flask para consultar o modelo e um dashboard com as métricas.

## O que tem aqui

- **Modelo:** `StackingClassifier` do scikit-learn com Random Forest e Gradient Boosting como modelos base e Regressão Logística como meta-modelo (`models.py`).
- **Pré-processamento:** imputação, padronização das colunas numéricas e one-hot das categóricas, num `ColumnTransformer` salvo junto com o modelo (`utils.py`).
- **Análise de corte por lucro:** além das métricas de classificação, o projeto calcula o lucro de cada limiar de decisão. Transação legítima aprovada rende 3% do valor e fraude aprovada custa 100% do valor (`main.py`).
- **API e dashboard:** `app.py` serve o dashboard em `/` e as rotas abaixo.

| Método | Rota | O que faz |
|---|---|---|
| GET | `/api/health` | Status do modelo carregado |
| POST | `/api/predict` | Classifica uma transação |
| POST | `/api/predict/batch` | Classifica uma lista de transações |
| GET | `/api/metrics` | Métricas do último treino |

Exemplo de corpo para `/api/predict`:

```json
{
  "tx_datetime": "2024-01-15 14:30:00",
  "tx_amount": 250.50,
  "card_id": "CARD_001",
  "terminal_id": "TERM_101"
}
```

## Resultados

Teste com 100.000 transações:

- **AUC-ROC:** 0,744
- Com o limiar padrão (0,5), o modelo aprova fraudes suficientes para dar prejuízo na simulação financeira.
- O melhor limiar encontrado (0,001) bloqueia praticamente tudo e zera o resultado. Ou seja, o modelo ainda não separa bem as classes para gerar lucro. É o principal ponto a melhorar.

![Comparação de modelos](static/plots/model_comparison.png)
![Curva de lucro por limiar](static/plots/profit_curve.png)
![Matriz de confusão](static/plots/confusion_matrix.png)

## Como rodar

O conjunto de dados (`arquivos/transactions_train-v1.feather`) e os modelos treinados (`.pkl`) não estão no repositório.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt flask flask-cors

# treina e salva os modelos (precisa do .feather em ./arquivos)
python models.py

# sobe a API e o dashboard em http://localhost:5000
python app.py
```

Os gráficos e o `metrics.json` em `static/plots/` são gerados pelo notebook `graficos.ipynb`.

## Tecnologias

Python · pandas · scikit-learn · Flask · Matplotlib · seaborn · Jupyter
