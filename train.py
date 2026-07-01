import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Tuple, Dict
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import xgboost as xgb
from configs import get_timezone, get_target

get_timezone()


def get_sets(split: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load feature matrix and target series for the given split (train or test)."""
    X = pd.read_csv(f'data/{split}.csv')
    y = pd.read_csv(f'data/y_{split}.csv').squeeze()
    return X, y


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> xgb.Booster:
    """Train an XGBoost regressor with early stopping evaluated on the test set."""
    params = {'max_depth': 8, 'booster': 'gbtree', 'eta': 0.1, 'objective': 'reg:squarederror'}
    dtrain = xgb.DMatrix(X_train, y_train)
    dtest = xgb.DMatrix(X_test, y_test)
    watchlist = [(dtrain, 'train'), (dtest, 'eval')]
    model = xgb.train(
        params, dtrain, 100,
        evals=watchlist,
        early_stopping_rounds=50,
        verbose_eval=True,
    )
    return model


def evaluate_model(
    model: xgb.Booster,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute RMSE, MAE, MAPE and SMAPE for the model predictions on the test set."""
    preds = model.predict(xgb.DMatrix(X_test))
    y = y_test.values
    rmse = np.sqrt(mean_squared_error(y, preds))
    mae = mean_absolute_error(y, preds)
    mape = mean_absolute_percentage_error(y, preds)
    smape = np.mean(2 * np.abs(y - preds) / (np.abs(y) + np.abs(preds)))
    return {'rmse': rmse, 'mae': mae, 'mape': mape, 'smape': smape}, preds


def main() -> None:
    """Train the XGBoost model, evaluate it, and serialize it to model.pkl."""
    print(f'Started train step at {datetime.now().strftime("%H:%M:%S")}')

    print('Reading train and test sets')
    X_train, y_train = get_sets('train')
    X_test, y_test = get_sets('test')

    print('Training model')
    model = train_model(X_train, y_train, X_test, y_test)

    print('Evaluating model')
    metrics, _ = evaluate_model(model, X_test, y_test)
    print(metrics)

    print('Saving model')
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print(f'Finished train step at {datetime.now().strftime("%H:%M:%S")}')


if __name__ == '__main__':
    main()
