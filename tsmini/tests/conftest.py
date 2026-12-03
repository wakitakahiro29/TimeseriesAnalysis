import numpy as np
import pandas as pd
import pytest

from tsmini import simulate_returns


@pytest.fixture(scope="session")
def ret():
    """5 系列、相関 0.3、年率ボラティリティ 20% の日次 return"""
    return simulate_returns(T=1500, N=5, vol=0.2, corr=0.3, seed=1)


def frame(values, start="2020-01-01", columns=None):
    values = np.asarray(values, float)
    if values.ndim == 1:
        values = values[:, None]
    idx = pd.bdate_range(start, periods=len(values))
    return pd.DataFrame(values, index=idx, columns=columns or [f"c{k}" for k in range(values.shape[1])])
