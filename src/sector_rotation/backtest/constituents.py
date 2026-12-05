"""按成分股把推荐标的映射到申万一级：标的 → 成分股权重 → 各申万一级行业占比。

成分来源：申万/中信行业指数用当前成分、总市值加权；ETF 用跟踪指数的最新权重（取不到用基金最近一期全部持仓）；
其他指数用最新权重。
都没有时，按名称对照表把简称归到单一申万一级的（如“非银”），用该一级行业指数的成分。缓存在 data/market/constituents.parquet（code, stock, weight, source, as_of），已拉过的代码不重拉。
成分是当前时点的，没有按研报外发日回溯。
"""

import re
import time

import pandas as pd

from ..config import CONFIG, PATHS
from ..normalize.industry import load_map, lookup
from .market import ETF
from .signals import RAW_ALIAS, candidates

COLUMNS = ["code", "stock", "weight", "source", "as_of"]


def cache_path():
    return PATHS["market"] / "constituents.parquet"


def named(raw, names):
    """标的名称在申万、中信任一级指数里的同名代码（不限研报所用体系）。"""
    raw = re.sub(r"\s", "", str(raw)).removesuffix("行业").removesuffix("板块")
    raw = RAW_ALIAS.get(raw, raw)
    table = names.sort_values(["level", "source"], ascending=[True, False])  # 同级时申万优先
    for name in (raw, raw + "Ⅱ", raw + "Ⅲ"):
        hit = table[table.name == name]
        if not hit.empty:
            return hit.ts_code.iloc[0]
    return None


def aliased(row, names, table):
    """名称对照表指向单一申万一级时，该行业指数的代码。"""
    found, _ = lookup(str(row.raw), row.release_date, table) if table is not None else ([], "")
    return named(found[0], names[names.source == "sw"]) if len(found) == 1 else None


def codes_for(row, names, table=None):
    others = [named(row.raw, names), aliased(row, names, table)]
    return candidates(row, names) + [code for code in others if code]


def latest(frame, date_column):
    return frame[frame[date_column] == frame[date_column].max()]


def fetch_one(pro, code, start, end):
    """ETF 或指数的成分：(股票, 权重, 来源, 日期)；取不到返回空表。"""
    index = code
    if ETF.match(code):
        info = pro.etf_basic(ts_code=code)
        index = info.index_code.iloc[0] if len(info) else None
    if index:
        table = pro.index_weight(index_code=index, start_date=start, end_date=end)
        if len(table):
            table = latest(table, "trade_date")
            return pd.DataFrame({"code": code, "stock": table.con_code, "weight": table.weight,
                                 "source": f"index_weight:{index}", "as_of": table.trade_date})
    if ETF.match(code):
        held = pro.fund_portfolio(ts_code=code)
        if len(held):
            # 一、三季报只披露前十大，优先用持股数最多的最近一期（半年报/年报为全部持仓）
            recent = held[held.end_date >= sorted(held.end_date.unique())[-3:][0]]
            period = recent.groupby("end_date").size().idxmax()
            held = held[held.end_date == period].drop_duplicates("symbol")
            return pd.DataFrame({"code": code, "stock": held.symbol, "weight": held.mkv,
                                 "source": "fund_portfolio", "as_of": period})
    return pd.DataFrame(columns=COLUMNS)


def build(pro, picks, names, members, market_value, end):
    """补齐 picks 里各标的的成分缓存；members 为行业指数成分，market_value() 返回 股票 -> 总市值（用到时才取）。"""
    path = cache_path()
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    table = load_map(PATHS["industry_map"])
    wanted = sorted({c for row in picks.itertuples() for c in codes_for(row, names, table)} - set(old.code))
    start, stop = f"{end - pd.Timedelta(days=120):%Y%m%d}", f"{end:%Y%m%d}"
    industry = {code: group.stock for code, group in members.groupby("index_code")}
    new, value = [], None
    for code in wanted:
        if code in industry:
            stocks = industry[code]
            value = market_value() if value is None else value
            new.append(pd.DataFrame({"code": code, "stock": stocks.values,
                                     "weight": stocks.map(value).fillna(0.0).values,
                                     "source": "members", "as_of": stop}))
        elif not code.endswith((".SI", ".CI")):
            got = fetch_one(pro, code, start, stop)
            if len(got):
                new.append(got)
            time.sleep(0.3)  # Tushare 限频
    if new:
        old = pd.concat([old, *new], ignore_index=True)
        old.to_parquet(path)
    return old


class Mapping:
    """成分缓存 + 个股所属申万一级 → 每个代码的个股权重与行业占比。"""

    def __init__(self, cache, members, names, table=None):
        sw1 = names[(names.source == "sw") & (names.level == 1)].set_index("ts_code").name
        rows = members[members.index_code.isin(sw1.index)].drop_duplicates("stock")
        industry = rows.set_index("stock").index_code.map(sw1)
        self.names, self.table, self.stocks, self.shares = names, table, {}, {}
        for code, group in cache.groupby("code"):
            weight = group.groupby("stock").weight.sum()
            if weight.sum() <= 0:
                continue
            weight = weight / weight.sum()
            self.stocks[code] = weight
            # 不在申万成分里的股票（如港股）不归任何行业，占比之和小于 1
            self.shares[code] = weight.groupby(weight.index.map(industry)).sum()

    def resolve(self, row):
        """这条推荐用哪个代码的成分；都没有成分返回 None。"""
        return next((c for c in codes_for(row, self.names, self.table) if c in self.stocks), None)

    def industries(self, row):
        """{申万一级: 占比}。有成分的：第一大行业占比不到 min_top_share 视为宽基/风格、返回空，
        否则保留占比达到 min_industry_share 的行业；没有成分的沿用名称对照表的结果；主题词和未映射为空。"""
        code = self.resolve(row)
        if code:
            share = self.shares[code]
            if not (share >= CONFIG["backtest"]["min_top_share"]).any():
                return {}
            return share[share >= CONFIG["backtest"]["min_industry_share"]].to_dict()
        return {} if ":" in str(row.industry) else {row.industry: 1.0}


def load(members=None, names=None):
    """只读本地缓存；还没有成分缓存时返回 None。"""
    root = PATHS["market"]
    if not cache_path().exists():
        return None
    members = pd.read_parquet(root / "members.parquet") if members is None else members
    names = pd.read_csv(root / "names.csv") if names is None else names
    return Mapping(pd.read_parquet(cache_path()), members, names, load_map(PATHS["industry_map"]))


def split_industries(picks, mapping):
    """把每条推荐按成分展开成一到多行申万一级（industry、share）；没有可归属行业的行去掉。

    picks 需带 taxonomy、code、raw、industry、release_date。
    """
    shares = [list(mapping.industries(row).items()) for row in picks.itertuples()]
    out = picks.assign(pair=shares).explode("pair").dropna(subset=["pair"])
    return out.assign(industry=out.pair.str[0], share=out.pair.str[1].astype(float)).drop(columns="pair")
