import pandas as pd

from sector_rotation.backtest.market import Market


class FakePro:
    def __init__(self):
        self.calls = []

    def _rows(self, code, days):
        return pd.DataFrame({"ts_code": code, "trade_date": days, "open": 1.0, "close": 1.0})

    def sw_daily(self, trade_date):
        return self._rows("801010.SI", [trade_date])

    def ci_daily(self, trade_date):
        return self._rows("CI005001.CI", [trade_date])

    def fund_daily(self, ts_code, start_date, end_date):
        self.calls.append((start_date, end_date))
        days = pd.bdate_range(start_date, end_date).strftime("%Y%m%d")
        return self._rows(ts_code, days)


def test_extending_range_both_ways_refetches_without_duplicates(tmp_path):
    market = Market.__new__(Market)
    market.root, market.pro = tmp_path, FakePro()
    code = "510300.SH"
    for first, last in [("2026-10-26", "2026-10-30"), ("2026-10-12", "2026-10-30"), ("2026-10-12", "2026-11-06")]:
        open_, _ = market.ensure([code], pd.bdate_range(first, last))
        assert open_[code].notna().all()
    assert market.pro.calls == [("20261026", "20261030"), ("20261012", "20261030"), ("20261012", "20261106")]
    market.ensure([code], pd.bdate_range("2026-10-19", "2026-10-30"))  # 已覆盖的区间不再请求
    assert len(market.pro.calls) == 3
