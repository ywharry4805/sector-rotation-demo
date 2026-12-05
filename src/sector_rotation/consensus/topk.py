"""券商共识策略：每个周一（非交易日顺延）开盘，取仍在有效期内的各券商策略中被推荐券商数最多的 top-k 个申万一级行业，等权持有一周。

一家券商对一个行业只记一票（该券商所有仍有效策略里的推荐取并集）；同票数按各券商内权重之和排序；
与第 k 名票数、权重完全相同的行业一并入选。
"""

import pandas as pd

from ..backtest.signals import sell_date, weights


def sw_weights(picks, mapping=None):
    """每篇研报每个策略的申万一级行业权重（可归属部分归一）：{(策略, docid): {行业: 权重}}。

    mapping 为成分股映射（backtest.constituents.Mapping）；没有时只用名称对照表的结果（主题词、未映射不计）。
    """
    out = {}
    for key, group in picks.groupby(["strategy_id", "docid"]):
        total = {}
        for row, weight in zip(group.itertuples(), weights(group)):
            if mapping:
                shares = mapping.industries(row)
            else:
                shares = {} if ":" in row.industry else {row.industry: 1.0}
            for industry, share in shares.items():
                total[industry] = total.get(industry, 0.0) + weight * share
        scale = sum(total.values())
        if scale:
            out[key] = {i: w / scale for i, w in total.items()}
    return out


def broker_weights(plans, industry_weights, day):
    """某一天各券商仍有效策略的申万一级行业权重：{券商: {行业: 权重}}，多个策略取平均（缺失按 0）。"""
    live = {}
    for sid, items in plans.items():
        now = [p for p in items if p["buy"] <= day and (p["sell"] is None or day <= p["sell"])]
        if now and (sid, now[-1]["docid"]) in industry_weights:
            live.setdefault(now[-1]["broker"], []).append(industry_weights[(sid, now[-1]["docid"])])
    return {broker: {i: sum(s.get(i, 0) for s in strategies) / len(strategies)
                     for i in {i for s in strategies for i in s}}
            for broker, strategies in live.items()}


def topk_plan(plans, industry_weights, codes, calendar, days, k):
    """返回共识策略的调仓计划与每期入选明细。codes: 申万一级行业名 -> 指数代码。"""
    plan, detail = [], []
    for monday in pd.date_range(min(p[0]["buy"] for p in plans.values()).to_period("W").start_time,
                                days[-1], freq="W-MON"):
        later = days[days >= monday]
        if not len(later):
            break
        day = later[0]
        by_broker = broker_weights(plans, industry_weights, day)
        table = {}
        for weights_ in by_broker.values():
            for industry, mean in weights_.items():
                votes, score = table.get(industry, (0, 0))
                table[industry] = (votes + 1, score + mean)
        ranked = sorted((i for i in table if i in codes), key=lambda i: table[i], reverse=True)
        chosen = [i for i in ranked if table[i] >= table[ranked[min(k, len(ranked)) - 1]]]  # 可选行业不足 k 个时全选 if ranked else []
        plan.append({"buy": day, "sell": sell_date(day, "weekly", calendar), "docid": "",
                     "weights": {codes[i]: 1 / len(chosen) for i in chosen}})
        detail += [{"buy_date": day, "industry": i, "votes": table[i][0], "brokers": len(by_broker)}
                   for i in chosen]
    return plan, detail
