import numpy as np
import pandas as pd
import pytest

from sector_rotation.analysis.factors import FACTORS, portfolio_exposure, raw_factors, standardize


def panel(days=80):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2026-01-05", periods=days)
    mkt = pd.Series(rng.normal(0, 1, days), index=idx)  # 百分比涨跌幅
    returns = {"A": 2 * mkt, "B": mkt, "C": pd.Series(rng.normal(0, 1, days), index=idx)}
    rows = [{"ts_code": code, "trade_date": day, "pct_chg": r[day], "total_mv": cap, "pb": pb, "pe_ttm": pe,
             "turnover_rate": 1.0}
            for code, r, cap, pb, pe in [("A", returns["A"], 1e6, 2.0, -5.0), ("B", returns["B"], 2e6, 4.0, 20.0),
                                         ("C", returns["C"], 4e6, 1.0, 10.0)] for day in idx]
    return pd.DataFrame(rows), pd.DataFrame({"trade_date": idx, "pct_chg": mkt.values})


def test_raw_factors_beta_value_and_size():
    data, market = panel()
    raw = raw_factors(data, market)
    last = {f: v.iloc[-1] for f, v in raw.items()}
    assert last["Beta"]["A"] == pytest.approx(2.0) and last["Beta"]["B"] == pytest.approx(1.0)
    assert last["估值"]["B"] == pytest.approx(0.25)  # 1 / PB
    assert np.isnan(last["盈利"]["A"]) and last["盈利"]["B"] == pytest.approx(0.05)  # 亏损（PE<0）为缺失
    assert last["规模"]["C"] == pytest.approx(np.log(4e6))
    assert last["残差波动"]["A"] == pytest.approx(0, abs=1e-9)  # A 完全由市场解释
    assert last["动量"].isna().all()  # 历史不足 270 日


def test_standardize_is_cap_weighted_zero_mean_unit_std():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(3, 50)), columns=[f"s{i}" for i in range(50)])
    cap = pd.DataFrame(rng.uniform(1, 5, size=(3, 50)), columns=frame.columns)
    z = standardize(frame, cap)
    assert ((z * cap).sum(axis=1) / cap.sum(axis=1)).abs().max() < 1e-9
    assert z.std(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_portfolio_exposure_normalizes_over_covered_holdings():
    day = pd.Timestamp("2026-11-02")
    exposure = pd.DataFrame({f: [1.0, 3.0] for f in FACTORS},
                            index=pd.MultiIndex.from_tuples([(day, "X"), (day, "Y")], names=["date", "index_code"]))
    weights = pd.DataFrame({"X": [0.3], "Y": [0.3], "ETF": [0.4]}, index=[day])  # ETF 没有暴露
    expo, coverage = portfolio_exposure(weights, exposure)
    assert expo["规模"].iloc[0] == pytest.approx(2.0)  # 只在 X、Y 上归一
    assert coverage.iloc[0] == pytest.approx(0.6)
