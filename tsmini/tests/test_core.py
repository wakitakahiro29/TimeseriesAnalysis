import numpy as np
import pandas as pd
import pytest

from conftest import frame
from tsmini import TS, Dimensionless, SimpleReturn, Vol, periods_per_year


def test_ts_is_abstract():
    with pytest.raises(TypeError):
        TS(frame([1.0, 2.0]))


def test_annualized_follows_time_power():
    r = SimpleReturn(frame([0.01, 0.02]), "D")
    v = Vol(frame([0.01, 0.02]), "D")
    assert np.allclose(r.annualized().to_numpy().ravel(), [2.52, 5.04])
    assert np.allclose(v.annualized().to_numpy().ravel(), np.array([0.01, 0.02]) * np.sqrt(252))


def test_numeric_freq():
    assert periods_per_year(365) == 365.0
    r = SimpleReturn(frame([0.01]), 365)
    assert np.isclose(r.annualized().iloc[0, 0], 3.65)
    with pytest.raises(ValueError):
        SimpleReturn(frame([0.01]), "X")
    with pytest.raises(ValueError):
        SimpleReturn(frame([0.01]), -1)


# ---- immutability ----

def test_data_and_freq_are_read_only():
    r = SimpleReturn(frame([0.01, 0.02]))
    with pytest.raises(AttributeError):
        r.data = frame([0.0, 0.0])
    with pytest.raises(AttributeError):
        r.freq = "M"


def test_mutating_original_or_returned_frame_does_not_change_ts():
    df = frame([0.01, 0.02])
    r = SimpleReturn(df)
    df.iloc[0, 0] = 99.0                                       # 元の DataFrame を書き換える
    out = r.data
    out.iloc[1, 0] = -99.0                                     # 受け取った DataFrame を書き換える
    assert r.data.iloc[0, 0] == 0.01 and r.data.iloc[1, 0] == 0.02


def test_rows_are_sorted_by_time():
    """新しい順に並んだ data を渡しても、古い順の data と同じになる"""
    df = frame([0.01, 0.02, 0.03])
    assert SimpleReturn(df[::-1]).data.equals(df)
    assert df[::-1].index[0] == df.index[-1]                   # 元の DataFrame は並べ替えない


# ---- apply の型 ----

def test_apply_defaults_to_dimensionless():
    r = SimpleReturn(frame([0.01, -0.02]))
    sq = r.apply(np.square)
    assert type(sq) is Dimensionless


def test_apply_with_explicit_cls_keeps_type():
    r = SimpleReturn(frame([0.01, -0.5]))
    clipped = r.apply(lambda d: d.clip(-0.1, 0.1), cls=type(r))
    assert type(clipped) is SimpleReturn
    assert clipped.data.iloc[1, 0] == -0.1


def test_between_keeps_type():
    r = SimpleReturn(frame(np.zeros(10)))
    assert type(r.between(r.data.index[2], r.data.index[5])) is SimpleReturn


def test_index_must_be_unique_dates():
    """文字列の日付や、同じ日付の重複は、並べ方が黙って狂うのでエラー"""
    df = frame([0.01, 0.02, 0.03])
    with pytest.raises(TypeError, match="pd.to_datetime"):
        SimpleReturn(df.set_axis(df.index.strftime("%Y-%m-%d")))
    with pytest.raises(ValueError, match="重複"):
        SimpleReturn(pd.concat([df, df.iloc[[1]]]))
