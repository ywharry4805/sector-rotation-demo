"""把研报抽取结果变成可回测的信号：策略身份、买卖日、标的代码与权重。

策略 = 券商 × 系列研报 × 策略名。买入日 = 外发日期之后的第一个交易日（开盘买入）；
周频持有 7 个自然日、月频（含频率缺失）持有到下一个自然月同一天，收盘卖出；同一策略有新研报则在新研报买入日调仓。
"""

import re
from fnmatch import fnmatch

import pandas as pd

from ..config import CONFIG, PATHS
from ..storage.db import read
from .market import CODE

# 研报里写的行业名与指数体系不一致，近似到最接近的指数（例如把申万食品饮料拆成食品、饮料、酒类）
RAW_ALIAS = {"酒类": "食品饮料", "饮料": "食品饮料"}
LEVELS = {"sw_l1": ["sw"], "citic_l1": ["ci"]}
PARENS = str.maketrans("()", "（）")


def strategy_name(name):
    return "（单一组合）" if pd.isna(name) else re.sub(r"^\d+月", "", re.sub(r"\s", "", name))


def load_picks(start, end):
    """窗口内各研报各策略的超配标的（6 次请求至少 3 次抽到），保留原文系列名/策略名；归并见 matching.apply。"""
    sql = f"""SELECT r.docid, r.broker, r.release_date, r.rebalance_frequency AS frequency,
        r.weight_type, r.universe_taxonomy AS taxonomy, r.consistent, p.strategy, p.industry,
        p.industry_raw AS raw, p.instrument_code AS code, p.weight
        FROM strategy_picks p JOIN reports r USING (docid)
        WHERE p.direction = 'overweight' AND p.votes >= 3
          AND r.release_date BETWEEN '{start:%Y-%m-%d}' AND '{end:%Y-%m-%d}'"""
    picks = read(PATHS["database"], sql)
    series = pd.read_csv(PATHS["candidates"], dtype={"source_report_id": str}).set_index(
        "source_report_id").系列名.fillna("")
    picks["series"] = (picks.docid.map(series).replace("", "（未标系列）")
                       .str.replace(r"W\d+&?", "", regex=True).str.translate(PARENS))
    picks["series_raw"], picks["strategy_raw"] = picks.series, picks.strategy.map(strategy_name)
    picks["release_date"] = pd.to_datetime(picks.release_date)
    ident = picks.broker + "｜" + picks.series_raw + "｜" + picks.strategy_raw
    drop = ident.map(lambda sid: any(fnmatch(sid, p) for p in CONFIG["backtest"]["exclude"]))
    return split_composite(picks[~drop].drop(columns=["series", "strategy"]))


FREQUENCY_GROUPS = ("周频", "月频及其他")


def by_frequency(picks, group):
    """按策略的调仓频率筛选：过半研报标周频的策略归“周频”，其余（月频、季频、缺失）归“月频及其他”。

    按策略而不是按单篇研报分，避免个别研报频率标法不同时把一个策略拆开；持有期仍按各篇研报自己的频率。
    picks 需带 strategy_id；group 不在 FREQUENCY_GROUPS 里时原样返回。
    """
    if group not in FREQUENCY_GROUPS:
        return picks
    reports = picks.drop_duplicates(["strategy_id", "docid"])
    weekly = reports.frequency.eq("weekly").groupby(reports.strategy_id).mean() > 0.5
    return picks[picks.strategy_id.map(weekly) == (group == "周频")]


def split_composite(picks):
    """没有代码、名称写成 “A/B” 的标的拆成两个，权重平分。"""
    names = picks.raw.astype(str).str.split("/").where(picks.code.isna(), picks.raw.map(lambda x: [x]))
    out = picks.assign(raw=names).explode("raw")
    out["weight"] = out.weight / names.map(len).loc[out.index]
    return out.reset_index(drop=True)


def candidates(row, names):
    """一个标的可用的行情代码，按优先级排列：研报给的代码 > 研报所用指数体系里的同名指数。"""
    out = [row.code] if isinstance(row.code, str) and CODE.match(row.code) else []
    raw = re.sub(r"\s", "", str(row.raw)).removesuffix("行业").removesuffix("板块")
    raw = RAW_ALIAS.get(raw, raw)
    for source in LEVELS.get(row.taxonomy, ["sw", "ci"]):
        table = names[names.source == source].sort_values("level")
        for name in (raw, raw + "Ⅱ", raw + "Ⅲ"):
            hit = table[table.name == name]
            if not hit.empty:
                out.append(hit.ts_code.iloc[0])
                break
    if row.taxonomy == "sw_l1" and not str(row.industry).startswith("unmapped:"):
        out += names[(names.source == "sw") & (names.level == 1) & (names.name == row.industry)].ts_code.tolist()
    return out


def all_codes(picks, names):
    """需要按代码单独拉取行情的标的（申万/中信指数整表已含，不在此列）。"""
    codes = {c for row in picks.itertuples() for c in candidates(row, names)}
    return sorted(c for c in codes if not c.endswith((".SI", ".CI")))


def sell_date(buy, frequency, days):
    """买入日之后的到期卖出日：到期日当天（非交易日则顺延）收盘；超出行情范围为 None。"""
    end = buy + (pd.Timedelta(days=CONFIG["backtest"]["weekly_days"]) if frequency == "weekly"
                 else pd.DateOffset(months=1))
    later = days[days >= end]
    return later[0] if len(later) else None


def weights(group):
    """给了比例（percent）就按比例归一化，否则等权。"""
    use = group.weight_type.iloc[0] == "percent" and group.weight.notna().all() and (group.weight > 0).all()
    raw = group.weight if use else pd.Series(1.0, index=group.index)
    return raw / raw.sum()


def build_plans(picks, names, calendar, open_, close):
    """每个策略的调仓计划（按买入日排序）与持仓明细。

    标的在买入日没有开收盘价就剔除，剩余权重重新归一；n_picks / n_covered 记录覆盖率。
    """
    plans, holdings = {}, []
    for (sid, docid), group in picks.groupby(["strategy_id", "docid"]):
        first = group.iloc[0]
        buy = calendar[calendar > first.release_date][0]
        if buy not in open_.index:
            continue
        sell = sell_date(buy, first.frequency, calendar)
        w, held = weights(group), {}
        for row in group.itertuples():
            code = next((c for c in candidates(row, names) if c in close.columns
                         and pd.notna(open_.at[buy, c]) and pd.notna(close.at[buy, c])), None)
            if code:
                weight, raws = held.get(code, (0, []))
                held[code] = (weight + w[row.Index], [*raws, row.raw])
        total = sum(weight for weight, _ in held.values())
        plans.setdefault(sid, []).append(
            {"docid": docid, "broker": first.broker, "buy": buy, "sell": sell, "n_picks": len(group),
             "n_covered": len(held), "frequency": first.frequency or "monthly",
             "weights": {c: weight / total for c, (weight, _) in held.items()}})
        holdings += [{"strategy_id": sid, "docid": docid, "buy_date": buy, "sell_date": sell, "ts_code": c,
                      "raw": "、".join(dict.fromkeys(raws)), "weight": weight / total}
                     for c, (weight, raws) in held.items()]
    return {sid: sorted(p, key=lambda x: x["buy"]) for sid, p in plans.items()}, holdings
