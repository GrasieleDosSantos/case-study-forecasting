import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import xgboost as xgb
from configs import get_timezone

get_timezone()

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

training_columns = pd.read_csv('data/training_columns.csv', header=None)[0].tolist()
history = pd.read_csv('data/history.csv')

with open('data/top_brands.json') as f:
    top_brands = json.load(f)


def prep_data(df):
    data = df.copy()

    # Group rare brands using the same top brands from training
    data['DES_MARCA_MATERIAL'] = data['DES_MARCA_MATERIAL'].where(
        data['DES_MARCA_MATERIAL'].isin(top_brands), 'Other'
    )

    # Aggregate to one row per (material, cycle)
    data = (
        data
        .groupby(['COD_MATERIAL', 'COD_CICLO'], as_index=False)
        .agg(
            VL_PRECO=('VL_PRECO', 'mean'),
            FLG_DATA=('FLG_DATA', 'first'),
            FLG_CAMPANHA_MKT_A=('FLG_CAMPANHA_MKT_A', 'first'),
            FLG_CAMPANHA_MKT_B=('FLG_CAMPANHA_MKT_B', 'first'),
            FLG_CAMPANHA_MKT_C=('FLG_CAMPANHA_MKT_C', 'first'),
            FLG_CAMPANHA_MKT_D=('FLG_CAMPANHA_MKT_D', 'first'),
            DES_CATEGORIA_MATERIAL=('DES_CATEGORIA_MATERIAL', 'first'),
            DES_MARCA_MATERIAL=('DES_MARCA_MATERIAL', 'first'),
        )
    )

    # Attach lag features from last known historical values per material
    history_sorted = history.sort_values(['COD_MATERIAL', 'COD_CICLO'])
    for lag in [1, 2, 3]:
        lag_vals = (
            history_sorted
            .groupby('COD_MATERIAL', as_index=False)
            .nth(-lag)[['COD_MATERIAL', 'QT_VENDA']]
            .rename(columns={'QT_VENDA': f'QT_VENDA_lag{lag}'})
        )
        data = data.merge(lag_vals, on='COD_MATERIAL', how='left')

    # Encode and align columns with training set
    data = pd.get_dummies(data, columns=['DES_CATEGORIA_MATERIAL', 'DES_MARCA_MATERIAL'], drop_first=True)
    data = data.reindex(columns=training_columns, fill_value=0)

    return data


def predict_xgb(new_data):
    # Collect (material, cycle) identifiers in the same order as prep_data produces
    identifiers = (
        new_data
        .groupby(['COD_MATERIAL', 'COD_CICLO'], as_index=False)
        .size()[['COD_MATERIAL', 'COD_CICLO']]
        .reset_index(drop=True)
    )

    df_prep = prep_data(new_data)
    preds = model.predict(xgb.DMatrix(df_prep))

    results = identifiers.copy()
    results['Predicted_QT_VENDA'] = preds
    results.to_excel('data/forecasted_values.xlsx', index=False)
    return results
