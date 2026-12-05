"""单券商（按策略）回测、券商等权组合、中证800全收益基准与券商共识 top-k 策略，结果存 data/backtest/。"""

import pandas as pd

from ..analysis.similarity import similarity
from ..config import CONFIG, PATHS
from ..consensus.topk import sw_weights, topk_plan
from ..storage.db import write
from . import constituents, matching
from .engine import run_strategy
from .excess import signal_excess
from .exposure import exposure_table
from .market import BENCHMARK, BENCHMARK_CODE, Market
from .metrics import combine, daily_returns, metrics
from .signals import all_codes, build_plans, load_picks

VARIANTS = {"全部研报": lambda p: p, "仅一致性通过": lambda p: p[p.consistent]}
ALL_BROKERS = "全部券商等权"


def frame(entity, level, broker, nav_turnover, first_buy, days):
    """一条曲线的日度记录：ret、nav（从当日起）、换手、是否已开始。"""
    ret = daily_returns(nav_turnover.nav)
    active = pd.Series(days >= first_buy, index=days) if first_buy is not None else pd.Series(False, index=days)
    return pd.DataFrame({"level": level, "entity": entity, "broker": broker, "date": days, "ret": ret.values,
                         "turnover": nav_turnover.turnover.values, "active": active.values})


def combined(members, entity, level, broker):
    """members: {名称: 日度记录}；等权合并为一条曲线。"""
    ret = pd.DataFrame({k: v.set_index("date").ret for k, v in members.items()})
    turnover = pd.DataFrame({k: v.set_index("date").turnover for k, v in members.items()})
    active = pd.DataFrame({k: v.set_index("date").active for k, v in members.items()})
    out = combine(ret, turnover, active).reset_index()
    return out.assign(level=level, entity=entity, broker=broker)


def with_nav(table):
    """每条曲线从其第一个有效日起累乘出净值，之前为 1。"""
    table = table.sort_values(["variant", "level", "entity", "date"]).copy()
    key = [table.variant, table.level, table.entity]
    table["nav"] = (1 + table.ret.where(table.active, 0.0)).groupby(key).cumprod()
    return table


def compute(picks, names, calendar, open_, close, exposure=None, mapping=None):
    """在 open_/close 的行索引所给的区间内回测 picks（区间内外发的研报）；不访问网络。

    返回 nav / metrics / holdings / signals / strategies / consensus / excess 等表，两种口径（variant）各一份；
    区间内没有可回测的信号时返回空字典。exposure 为行业指数的因子暴露（可选），有则同时输出组合的因子暴露。
    mapping 为成分股映射（可选），用于共识与相似度的行业归属。
    """
    days = open_.index
    sw = names[(names.source == "sw") & (names.level == 1)].set_index("name").ts_code
    returns, signals, holdings, picks_k, strategies, similar, exposures = [], [], [], [], [], [], []
    excess = []
    for variant, keep in VARIANTS.items():
        subset = keep(picks)
        plans, held = build_plans(subset, names, calendar, open_, close)
        if not plans:
            continue
        curves, weights = {}, {}
        for sid, plan in plans.items():
            broker = plan[0]["broker"]
            first = next((p["buy"] for p in plan if p["weights"]), None)
            daily, weights[("strategy", sid)] = run_strategy(plan, open_, close)
            curves[sid] = frame(sid, "strategy", broker, daily, first, days)
            signals += [{"variant": variant, "strategy_id": sid, "docid": p["docid"], "buy_date": p["buy"],
                         "sell_date": p["sell"], "frequency": p["frequency"], "n_picks": p["n_picks"],
                         "n_covered": p["n_covered"]} for p in plan]
        brokers = {}
        for broker in sorted({c.broker.iloc[0] for c in curves.values()}):
            members = {k: v for k, v in curves.items() if v.broker.iloc[0] == broker}
            brokers[broker] = combined(members, broker, "broker", broker)
        everything = combined(brokers, ALL_BROKERS, "combo", "")
        bench = close[BENCHMARK_CODE].ffill().pct_change()
        bench.iloc[0] = close[BENCHMARK_CODE].iloc[0] / open_[BENCHMARK_CODE].iloc[0] - 1
        bench = pd.DataFrame({"level": "benchmark", "entity": BENCHMARK, "broker": "", "date": days,
                              "ret": bench.values, "turnover": 0.0, "active": True})
        parts = [*curves.values(), *brokers.values(), everything, bench]
        industry_weights = sw_weights(subset, mapping)
        for k in CONFIG["backtest"]["consensus_k"]:
            plan, detail = topk_plan(plans, industry_weights, sw.to_dict(), calendar, days, k)
            first = next((p["buy"] for p in plan if p["weights"]), None)
            daily, weights[("consensus", f"共识Top{k}")] = run_strategy(plan, open_, close)
            parts.append(frame(f"共识Top{k}", "consensus", "", daily, first, days))
            picks_k += [{"variant": variant, "k": k, **d} for d in detail]
        if exposure is not None:
            exposures.append(exposure_table(variant, weights, curves, brokers, everything, exposure, sw.values))
        excess.append(signal_excess(plans, open_, close, [BENCHMARK_CODE]).assign(variant=variant))
        similar.append(similarity(plans, industry_weights, days).assign(variant=variant))
        returns.append(pd.concat(parts).assign(variant=variant))
        holdings += [{"variant": variant, **h} for h in held]
        strategies += [{"variant": variant, "strategy_id": sid, "broker": p[0]["broker"],
                        "series": sid.split("｜")[1], "strategy": sid.split("｜")[2],
                        "frequency": p[0]["frequency"], "n_reports": len(p)} for sid, p in plans.items()]
    if not returns:
        return {}
    nav = with_nav(pd.concat(returns))
    table = pd.DataFrame([
        {"variant": v, "level": lv, "entity": e, "broker": b, **metrics(g.set_index("date").ret,
                                                                         g.set_index("date").active,
                                                                         g.set_index("date").turnover)}
        for (v, lv, e, b), g in nav.groupby(["variant", "level", "entity", "broker"])])
    held = pd.DataFrame(holdings)
    label = names.drop_duplicates("ts_code").set_index("ts_code").name
    held["inst_name"] = held.ts_code.map(label).fillna(held.raw)
    return {"backtest_nav": nav, "backtest_metrics": table, "backtest_holdings": held,
               "backtest_excess": pd.concat(excess),
               "backtest_signals": pd.DataFrame(signals), "backtest_strategies": pd.DataFrame(strategies),
               "backtest_consensus": pd.DataFrame(
                   picks_k, columns=["variant", "k", "buy_date", "industry", "votes", "brokers"]), "backtest_similarity": pd.concat(similar),
            "backtest_exposure": pd.concat(exposures) if exposures else pd.DataFrame()}


def run(start, end):
    """拉行情并回测 [start, end] 内外发的研报，结果存 data/backtest/ 与 DuckDB；同时存下输入快照供看板现算。"""
    market, out = Market(), PATHS["backtest"]
    out.mkdir(parents=True, exist_ok=True)
    calendar = market.calendar(start - pd.Timedelta(days=10), end + pd.Timedelta(days=60))
    days = calendar[(calendar >= start) & (calendar <= end)]
    names, picks = market.names(), load_picks(start, end)
    open_, close = market.ensure([*all_codes(picks, names), BENCHMARK_CODE], days)
    registry = matching.load()
    new = matching.propose(picks, registry)
    if len(new):
        registry = pd.concat([registry, new], ignore_index=True)
        matching.save(registry)
    picks.to_csv(out / "picks.csv", index=False)
    exposure = pd.read_parquet(PATHS["factors"]) if PATHS["factors"].exists() else None
    members = market.members()
    constituents.build(market.pro, picks, names, members, lambda: market.market_value(end), end)
    results = compute(matching.apply(picks, registry), names, calendar, open_, close, exposure,
                      constituents.load(members, names))
    for name, df in results.items():
        df.to_csv(out / f"{name.removeprefix('backtest_')}.csv", index=False)
    write(PATHS["database"], **results)
    return results
