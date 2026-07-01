import os
import time


def get_path() -> str:
    """Return the path to the raw input dataset."""
    return 'output.csv'


def get_timezone() -> bool:
    """Set the process timezone to America/Sao_Paulo."""
    os.environ['TZ'] = 'America/Sao_Paulo'
    time.tzset()
    return True


def get_target() -> str:
    """Return the name of the target variable."""
    return 'QT_VENDA'


def get_time_variable() -> str:
    """Return the name of the time variable."""
    return 'COD_CICLO'
