"""单期超额：每条信号的持仓收益减去同一持有期的基准（中证800全收益）收益。

与净值回测不同，只看有持仓的时段，不受空仓现金影响，用来回答“选的行业有没有跑赢”。
"""

import numpy as np
import pandas as pd

COLUMNS = ["strategy_id", "broker", "docid", "buy_date", "end_date", "frequency", "ret", "bench", "excess"]


def signal_excess(plans, open_, close, universe):
    """plans 同 build_plans；universe 为基准行业指数代码。

    买入日开盘进；到期日收盘出，到期前已有同一策略的新信号则在新买入日开盘出（与回测调仓一致）；
    到期日超出行情范围的算到最后一个交易日收盘。
    """
    days, filled = open_.index, close.ffill()
    rows = []
    for sid, plan in plans.items():
        entries = sorted({p["buy"]: p for p in plan if p["weights"]}.items())
        for i, (buy, p) in enumerate(entries):
            sell = p["sell"] if p["sell"] is not None and p["sell"] <= days[-1] else None
            end = sell if sell is not None else days[-1]
            following = entries[i + 1][0] if i + 1 < len(entries) else None
            if following is not None and following <= end:
                end, exit_ = following, open_.loc[following].fillna(filled.shift().loc[following])
            else:
                exit_ = filled.loc[end]
            change = exit_ / open_.loc[buy] - 1
            weight = pd.Series(p["weights"])
            ret = float((change[weight.index].fillna(0.0) * weight).sum())
            bench = float(change[list(universe)].mean())
            rows.append((sid, p["broker"], p["docid"], buy, end, p["frequency"], ret, bench, ret - bench))
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(table, by):
    """按 by 分组：期数、平均单期收益、同期基准、平均超额、超额中位数、跑赢比例。"""
    return table.groupby(by).agg(
        期数=("excess", "size"), 平均单期收益=("ret", "mean"), 同期基准=("bench", "mean"),
        平均超额=("excess", "mean"), 超额中位数=("excess", "median"),
        跑赢比例=("excess", lambda x: (x > 0).mean()))


def interval(table, draws=2000, seed=0):
    """平均超额的 95% 区间：按买入周整组重抽样（同一周的信号高度相关）；少于 2 周返回 None。"""
    weeks = [g.excess.to_numpy() for _, g in table.groupby(table.buy_date.dt.to_period("W"))]
    if len(weeks) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean()
             for _ in range(draws)]
    return tuple(np.percentile(means, [2.5, 97.5]))
