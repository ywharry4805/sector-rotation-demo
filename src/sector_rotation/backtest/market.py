"""Tushare 行情缓存（开盘价、收盘价）：申万/中信指数按交易日整表拉取，ETF 与其他指数按代码拉取。

缓存在 data/market/：prices.parquet（ts_code, trade_date, open, close）、names.csv（指数名称表）、
codes.csv（已按代码拉取过的代码及截止日，含没有数据的）。
"""

import re

import pandas as pd
import tushare as ts
from dotenv import dotenv_values

from ..config import PATHS

ETF = re.compile(r"^(1[5-9]\d{4}|5\d{5})\.(SH|SZ)$")
CODE = re.compile(r"^\d{6}\.(SH|SZ|CSI|SI|CI)$")
BULK = {"sw": "sw_daily", "ci": "ci_daily"}
BENCHMARK = "中证800全收益"
BENCHMARK_CODE, PRICE_CODE = "H00906.CSI", "000906.SH"  # 全收益指数、对应的价格指数


def wide(cache):
    """长表 -> (开盘价, 收盘价) 日期 × 代码 宽表。"""
    cache = cache.assign(trade_date=pd.to_datetime(cache.trade_date))
    table = cache.pivot(index="trade_date", columns="ts_code", values=["open", "close"])
    return table["open"], table["close"]


def cached():
    """只读本地缓存（不需要 token）：交易日历、指数名称表、开盘价、收盘价。"""
    root = PATHS["market"]
    calendar = pd.DatetimeIndex(pd.read_csv(root / "calendar.csv", parse_dates=["date"]).date)
    return (calendar, pd.read_csv(root / "names.csv"), *wide(pd.read_parquet(root / "prices.parquet")))


def save_calendar(path, days):
    """与已缓存的交易日合并：factors 与 backtest 区间不同，互相覆盖会截短看板用的日历。"""
    if path.exists():
        days = days.union(pd.DatetimeIndex(pd.read_csv(path, parse_dates=["date"]).date))
    days.to_series().to_csv(path, index=False, header=["date"])


class Market:
    def __init__(self):
        self.root = PATHS["market"]
        self.root.mkdir(parents=True, exist_ok=True)
        self.pro = ts.pro_api(dotenv_values(".env")["TUSHARE_TOKEN"])

    def calendar(self, start, end):
        cal = self.pro.trade_cal(exchange="SSE", start_date=f"{start:%Y%m%d}", end_date=f"{end:%Y%m%d}")
        days = pd.DatetimeIndex(sorted(pd.to_datetime(cal[cal.is_open == 1].cal_date)))
        save_calendar(self.root / "calendar.csv", days)
        return days

    def last_day(self, until=None):
        """不晚于 until（默认昨天，上海时间）的最近一个已有行情的交易日。"""
        until = until or pd.Timestamp.now("Asia/Shanghai").tz_localize(None).normalize() - pd.Timedelta(days=1)
        recent = self.pro.index_daily(ts_code=PRICE_CODE, start_date=f"{until - pd.Timedelta(days=30):%Y%m%d}",
                                      end_date=f"{until:%Y%m%d}")
        return pd.Timestamp(recent.trade_date.max())

    def market_value(self, until):
        """股票 -> 总市值（不晚于 until 的最近交易日）。"""
        day = self.last_day(until)
        table = self.pro.daily_basic(trade_date=f"{day:%Y%m%d}")[["ts_code", "total_mv"]]
        if table.empty:
            raise ValueError(f"{day:%Y-%m-%d} 还取不到总市值，稍后重试")
        return table.set_index("ts_code").total_mv

    def names(self):
        """申万（2021 版 L1-L3）与中信（L1-L3）指数名称表：source, ts_code, name, level。"""
        path = self.root / "names.csv"
        if not path.exists():
            sw = pd.concat([self.pro.index_classify(level=lv, src="SW2021").assign(level=i)
                            for i, lv in enumerate(["L1", "L2", "L3"], 1)])
            sw = sw.rename(columns={"index_code": "ts_code", "industry_name": "name"})
            member = self.pro.ci_index_member(is_new="Y")
            ci = pd.concat([member[[f"l{i}_code", f"l{i}_name"]].set_axis(["ts_code", "name"], axis=1)
                            .assign(level=i) for i in (1, 2, 3)]).drop_duplicates()
            pd.concat([sw.assign(source="sw"), ci.assign(source="ci")])[
                ["source", "ts_code", "name", "level"]].to_csv(path, index=False)
        return pd.read_csv(path)

    def _cache(self):
        path = self.root / "prices.parquet"
        return pd.read_parquet(path) if path.exists() else pd.DataFrame(
            columns=["ts_code", "trade_date", "open", "close"])

    def _save(self, frame):
        frame.to_parquet(self.root / "prices.parquet")

    def ensure(self, codes, days):
        """补齐 days 内申万/中信整表，以及 codes 里缺的 ETF/指数；返回 (开盘价, 收盘价) 宽表。"""
        cache = self._cache()
        have = set(cache[cache.ts_code == "801010.SI"].trade_date)
        new = []
        for day in (d for d in days if f"{d:%Y%m%d}" not in have):
            for source, api in BULK.items():
                new.append(getattr(self.pro, api)(trade_date=f"{day:%Y%m%d}")[
                    ["ts_code", "trade_date", "open", "close"]])
        path = self.root / "codes.csv"
        # 每个代码已拉取过的 (起始日, 截止日)；旧缓存没有起始日，视为未知、重拉一次
        seen = {}
        if path.exists():
            old = pd.read_csv(path, dtype=str).reindex(columns=["code", "start", "end"]).fillna("")
            seen = {r.code: (r.start, r.end) for r in old.itertuples()}
        start, end = f"{days[0]:%Y%m%d}", f"{days[-1]:%Y%m%d}"
        for code in sorted(set(codes)):
            first, last = seen.get(code, ("", ""))
            if first and first <= start and last >= end:
                continue
            fetch_start, fetch_end = min(first or start, start), max(last, end)
            if code == BENCHMARK_CODE:
                new.append(self.total_return(fetch_start, fetch_end))
            else:
                api = self.pro.fund_daily if ETF.match(code) else self.pro.index_daily
                new.append(api(ts_code=code, start_date=fetch_start, end_date=fetch_end)[
                    ["ts_code", "trade_date", "open", "close"]])
            seen[code] = (fetch_start, fetch_end)
        if new:
            # 重拉区间会与缓存重叠，去重后再写盘和透视
            cache = pd.concat([cache, *new]).drop_duplicates(["ts_code", "trade_date"], keep="last")
            self._save(cache)
            pd.DataFrame([(c, *span) for c, span in seen.items()],
                         columns=["code", "start", "end"]).to_csv(path, index=False)
        open_, close = wide(cache)
        return open_.reindex(days), close.reindex(days)

    def total_return(self, start, end):
        """基准全收益指数；它没有开盘价，用价格指数的当日 开盘/收盘 换算（分红只影响隔夜，盘中涨跌两者相同）。"""
        total = self.pro.index_daily(ts_code=BENCHMARK_CODE, start_date=start, end_date=end)
        price = self.pro.index_daily(ts_code=PRICE_CODE, start_date=start, end_date=end).set_index("trade_date")
        ratio = total.trade_date.map(price.open / price.close)
        return total.assign(open=total.close * ratio)[["ts_code", "trade_date", "open", "close"]]

    def stocks(self, days):
        """全市场个股日线与估值（收盘、涨跌幅、成交额、换手率、PE、PB、市值），按交易日缓存、可断点续拉。"""
        path = self.root / "stocks.parquet"
        cache = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        have = set(cache.trade_date) if len(cache) else set()
        new = []
        for i, day in enumerate((d for d in days if f"{d:%Y%m%d}" not in have), 1):
            key = f"{day:%Y%m%d}"
            daily = self.pro.daily(trade_date=key)[["ts_code", "trade_date", "close", "pct_chg", "amount"]]
            basic = self.pro.daily_basic(trade_date=key)[
                ["ts_code", "turnover_rate", "pe_ttm", "pb", "total_mv", "circ_mv"]]
            new.append(daily.merge(basic, on="ts_code", how="left"))
            if i % 10 == 0:
                cache = pd.concat([cache, *new])
                cache.to_parquet(path)
                new = []
        if new:
            cache = pd.concat([cache, *new])
            cache.to_parquet(path)
        return cache

    def members(self):
        """申万（L1-L3）与中信（L1-L3）行业指数的成分股（当前成分）：(指数代码, 股票代码)。"""
        path = self.root / "members.parquet"
        if not path.exists():
            sw = [self.pro.index_member_all(l1_code=code, is_new="Y") for code in
                  self.names().query("source == 'sw' and level == 1").ts_code]
            frames = [pd.concat(sw)[[f"l{i}_code", "ts_code"]].set_axis(["index_code", "stock"], axis=1)
                      for i in (1, 2, 3)]
            ci = self.pro.ci_index_member(is_new="Y")
            frames += [ci[[f"l{i}_code", "ts_code"]].set_axis(["index_code", "stock"], axis=1) for i in (1, 2, 3)]
            pd.concat(frames).dropna().drop_duplicates().to_parquet(path)
        return pd.read_parquet(path)

    def market_index(self, days):
        """沪深 300 日涨跌幅，用来估计个股 Beta。"""
        path = self.root / "csi300.csv"
        old = pd.read_csv(path, dtype={"trade_date": str}) if path.exists() else pd.DataFrame(columns=["trade_date"])
        if f"{days[-1]:%Y%m%d}" not in set(old.trade_date) or f"{days[0]:%Y%m%d}" not in set(old.trade_date):
            old = self.pro.index_daily(ts_code="000300.SH", start_date=f"{days[0]:%Y%m%d}",
                                       end_date=f"{days[-1]:%Y%m%d}")[["trade_date", "pct_chg"]]
            old.to_csv(path, index=False)
        return old

