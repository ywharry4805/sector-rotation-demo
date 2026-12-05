"""单个策略的日频回测：开盘买入、持有到到期日收盘卖出，期间有新计划则在新买入日开盘调仓。

净值以前一个交易日收盘为 1；闲置资金按现金处理（收益 0）；无成本。
换手率 = (买入金额 + 卖出金额) / 2 / 当时净值，即单边换手；首次建仓为 0.5，满仓换成另一组标的为 1。
"""

import pandas as pd


def ratio(new, old):
    return new / old if pd.notna(new) and pd.notna(old) and old > 0 else 1.0


def run_strategy(plan, open_, close):
    """plan: 按买入日排序的 [{buy, sell, weights}]；open_/close: 日期 × 代码 的价格表。

    返回 (每日 DataFrame（nav, turnover）, 每日收盘持仓权重 日期 × 代码，占净值的比例，现金不含)。
    """
    days = open_.index
    nav, turnover = pd.Series(1.0, index=days), pd.Series(0.0, index=days)
    buys = {p["buy"]: p for p in plan if p["weights"]}
    values, cash, sell = {}, 1.0, None
    held = []
    for i, day in enumerate(days):
        if i:
            for code in values:
                values[code] *= ratio(open_.at[day, code], close.at[days[i - 1], code])
        if day in buys:
            total = cash + sum(values.values())
            target = {c: w * total for c, w in buys[day]["weights"].items()}
            codes = values.keys() | target.keys()
            traded = sum(abs(target.get(c, 0) - values.get(c, 0)) for c in codes)
            turnover[day] += traded / 2 / total
            values, cash, sell = target, total - sum(target.values()), buys[day]["sell"]
        for code in values:
            values[code] *= ratio(close.at[day, code], open_.at[day, code])
        if values and sell is not None and day >= sell:
            total = cash + sum(values.values())
            turnover[day] += sum(values.values()) / 2 / total
            values, cash = {}, total
        nav[day] = cash + sum(values.values())
        held.append({c: v / nav[day] for c, v in values.items()})
    return pd.DataFrame({"nav": nav, "turnover": turnover}), pd.DataFrame(held, index=days).fillna(0.0)
