import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Tuple
from configs import get_timezone, get_path, get_target

get_timezone()

LAGS = [1, 2, 3]
TOP_N_BRANDS = 10
TRAIN_QUANTILE = 0.8


def get_dataset() -> pd.DataFrame:
    """Load the raw dataset from the configured path."""
    return pd.read_csv(get_path())


def group_rare_brands(df: pd.DataFrame, top_n: int = TOP_N_BRANDS) -> Tuple[pd.DataFrame, List[str]]:
    """Replace brands outside the top N most frequent with 'Other'.

    Returns the modified DataFrame and the list of top brand names,
    which must be saved and reused at inference time to ensure consistent encoding.
    """
    top_brands = df['DES_MARCA_MATERIAL'].value_counts().nlargest(top_n).index.tolist()
    df['DES_MARCA_MATERIAL'] = df['DES_MARCA_MATERIAL'].where(
        df['DES_MARCA_MATERIAL'].isin(top_brands), 'Other'
    )
    return df, top_brands


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with more than 40% missing values, then drop remaining null rows."""
    for col in df.columns:
        if df[col].isna().sum() / len(df) > 0.4:
            df.drop(col, axis=1, inplace=True)
    df.dropna(inplace=True)
    return df


def aggregate_by_material_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw rows to one row per (COD_MATERIAL, COD_CICLO).

    QT_VENDA is summed; VL_PRECO is averaged; all flag and category columns
    take the first value within the group (they are cycle-level constants).
    """
    return (
        df
        .groupby(['COD_MATERIAL', 'COD_CICLO'], as_index=False)
        .agg(
            QT_VENDA=('QT_VENDA', 'sum'),
            VL_PRECO=('VL_PRECO', 'mean'),
            FLG_DATA=('FLG_DATA', 'first'),
            FLG_CAMPANHA_MKT_A=('FLG_CAMPANHA_MKT_A', 'first'),
            FLG_CAMPANHA_MKT_B=('FLG_CAMPANHA_MKT_B', 'first'),
            FLG_CAMPANHA_MKT_C=('FLG_CAMPANHA_MKT_C', 'first'),
            FLG_CAMPANHA_MKT_D=('FLG_CAMPANHA_MKT_D', 'first'),
            DES_CATEGORIA_MATERIAL=('DES_CATEGORIA_MATERIAL', 'first'),
            DES_MARCA_MATERIAL=('DES_MARCA_MATERIAL', 'first'),
        )
        .sort_values(['COD_MATERIAL', 'COD_CICLO'])
    )


def add_lag_features(df: pd.DataFrame, lags: List[int] = LAGS) -> pd.DataFrame:
    """Add lagged QT_VENDA features per material to provide temporal context to XGBoost."""
    for lag in lags:
        df[f'QT_VENDA_lag{lag}'] = df.groupby('COD_MATERIAL')['QT_VENDA'].shift(lag)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode DES_CATEGORIA_MATERIAL and DES_MARCA_MATERIAL."""
    return pd.get_dummies(
        df, columns=['DES_CATEGORIA_MATERIAL', 'DES_MARCA_MATERIAL'], drop_first=True
    )


def split_by_cycle(
    df: pd.DataFrame,
    target: str,
    quantile: float = TRAIN_QUANTILE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Split the dataset into train and test using a cycle-aligned cutoff.

    All rows whose COD_CICLO is at or below the given quantile go to train;
    the rest go to test. This mirrors the temporal structure used in the
    ARIMA cross-validation and avoids leaking future cycles into training.
    """
    cutoff = df['COD_CICLO'].quantile(quantile, interpolation='lower')
    train_mask = df['COD_CICLO'] <= cutoff
    test_mask = df['COD_CICLO'] > cutoff
    feature_cols = [c for c in df.columns if c != target]
    X_train = df.loc[train_mask, feature_cols]
    X_test = df.loc[test_mask, feature_cols]
    y_train = df.loc[train_mask, target]
    y_test = df.loc[test_mask, target]
    return X_train, X_test, y_train, y_test, feature_cols


def main() -> None:
    """Run the full preprocessing pipeline and save all outputs to data/."""
    print(f'Started preprocess step at {datetime.now().strftime("%H:%M:%S")}')

    df = get_dataset()

    print('Grouping rare brands')
    df, top_brands = group_rare_brands(df)

    print('Handling missing values')
    df = handle_missing_values(df)

    print('Aggregating by material and cycle')
    df = aggregate_by_material_cycle(df)

    print('Adding lag features')
    df = add_lag_features(df)

    print('Encoding categorical variables')
    df = encode_categoricals(df)
    df.dropna(inplace=True)

    target = get_target()
    X_train, X_test, y_train, y_test, feature_cols = split_by_cycle(df, target)

    print(f'Train set: {len(X_train)} rows | Test set: {len(X_test)} rows')

    print('Saving datasets and metadata')
    X_train.to_csv('data/train.csv', index=False)
    X_test.to_csv('data/test.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)
    df[['COD_MATERIAL', 'COD_CICLO', 'QT_VENDA']].to_csv('data/history.csv', index=False)
    pd.Series(feature_cols).to_csv('data/training_columns.csv', index=False, header=False)
    with open('data/top_brands.json', 'w') as f:
        json.dump(top_brands, f)

    print(f'Finished preprocess step at {datetime.now().strftime("%H:%M:%S")}')


if __name__ == '__main__':
    main()
