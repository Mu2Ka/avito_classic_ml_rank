"""Локальный MLflow по умолчанию, DagsHub по флагу --dagshub."""

import os

import mlflow
from dotenv import load_dotenv


DAGSHUB_URI = 'https://dagshub.com/Mu2Ka/avito_classic_ml_rank.mlflow'


def remote_uri():
    """Возвращает адрес MLflow и настраивает авторизацию для DagsHub."""
    load_dotenv()
    uri = os.getenv('MLFLOW_TRACKING_URI') or DAGSHUB_URI
    if not uri.startswith('https://dagshub.com/'):
        return uri

    os.environ.setdefault('MLFLOW_TRACKING_USERNAME', 'Mu2Ka')
    if not os.getenv('MLFLOW_TRACKING_PASSWORD'):
        try:
            from dagshub.auth import get_token
        except ImportError as error:
            raise SystemExit('Для --dagshub выполни python -m pip install dagshub и dagshub login') from error
        os.environ['MLFLOW_TRACKING_PASSWORD'] = get_token(host='https://dagshub.com', fail_if_no_token=True)
    return uri


def setup(direction, *, dagshub=False):
    """Выбирает хранилище MLflow и направление эксперимента."""
    uri = remote_uri() if dagshub else 'sqlite:///mlflow.db'
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(direction)
