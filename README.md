# Estudo de caso: previsão de vendas

## Contexto

O objetivo deste projeto é prever a quantidade de vendas (`QT_VENDA`) de produtos em ciclos futuros, apoiando decisões de planejamento de demanda e gestão de estoque.

Os dados são organizados em ciclos temporais (`COD_CICLO`), onde cada linha representa a venda de um produto específico (`COD_MATERIAL`) em um determinado ciclo. As variáveis disponíveis incluem informações sobre o produto (categoria e marca), o ciclo (indicador de datas festivas e campanhas de marketing) e o preço praticado.

Dado que cada produto possui seu próprio histórico de vendas, o problema é tratado como uma previsão de séries temporais múltiplas — uma série por produto. Dois modelos são comparados:

- **ARIMA / SARIMA**: modelos estatísticos clássicos de séries temporais, treinados individualmente por produto via validação cruzada temporal.
- **XGBoost**: modelo de gradient boosting treinado com features de lag de vendas por produto e variáveis exógenas do ciclo, permitindo capturar padrões entre produtos de forma conjunta.

## Instruções para inferência

Este repositório contém os scripts preprocess.py, train.py e inference.py e o arquivo configs.py com configurações pré especificadas.
Para retreinar o modelo, atualize no arquivo configs.py o caminho para o conjunto de dados, que deve estar no formato csv. Depois, execute o script preprocess.py para fazer o pré-processamento dos dados. Se bem sucedido, execute o script train.py. Esta execução deve retornar um dicionário com as métricas de desempenho, o modelo serializado no formato .pkl e a lista de features utilizada no treino.

Para realizar o forecasting de novos dados, eles devem ser fornecidos no formato de um dataframe do pandas. Faça o import da função de inferência e passe o dataframe como parâmetro, do seguinte modo:

```python

from inference import predict_xgb

predict_xgb(new_data)

```

As predições serão salvas dentro da pasta "data" no fomato xlsx.