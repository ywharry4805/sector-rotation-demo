"""组合的因子暴露：策略（引擎的每日持仓）、券商（其有效策略等权）、共识、基准，及相对基准的主动暴露。"""

import pandas as pd

from ..analysis.factors import FACTORS, portfolio_exposure


def mean_of(members, active):
    """每日对已开始的成员取均值；members: {名: 日期 × 列}，active: {名: 日期 → bool}。"""
    flags = pd.DataFrame({k: active[k] for k in members})
    columns = next(iter(members.values())).columns
    return pd.DataFrame({c: pd.DataFrame({k: v[c] for k, v in members.items()}).where(flags).mean(axis=1)
                         for c in columns})


def long(variant, level, entity, broker, expo, coverage, bench):
    """宽表 -> 长表，附相对基准的主动暴露。"""
    active = expo - bench.reindex(expo.index)
    out = pd.concat([expo.stack().rename("value"), active.stack().rename("active_value")], axis=1)
    out = out.rename_axis(["date", "factor"]).reset_index()
    return out.assign(variant=variant, level=level, entity=entity, broker=broker,
                      coverage=out.date.map(coverage))


def exposure_table(variant, weights, curves, brokers, everything, exposure, sw_codes):
    """weights: {(级别, 名称): 每日持仓权重}；curves / brokers / everything 为回测的日度记录。"""
    bench = exposure[exposure.index.get_level_values("index_code").isin(sw_codes)][FACTORS].groupby(
        level="date").mean()
    per = {key: portfolio_exposure(w, exposure) for key, w in weights.items()}
    flags = lambda f: f.set_index("date").active  # noqa: E731
    pieces = [long(variant, level, name, curves[name].broker.iloc[0] if level == "strategy" else "", e, c, bench)
              for (level, name), (e, c) in per.items()]
    mean_expo = {}
    for broker, frame in brokers.items():
        sids = [s for s, c in curves.items() if c.broker.iloc[0] == broker]
        active = {s: flags(curves[s]) for s in sids}
        expo = mean_of({s: per[("strategy", s)][0] for s in sids}, active)
        covered = mean_of({s: per[("strategy", s)][1].to_frame("c") for s in sids}, active).c
        mean_expo[broker] = expo
        pieces.append(long(variant, "broker", broker, broker, expo, covered, bench))
    members = {b: mean_expo[b] for b in brokers}
    expo = mean_of(members, {b: flags(f) for b, f in brokers.items()})
    pieces.append(long(variant, "combo", "全部券商等权", "", expo, pd.Series(dtype=float), bench))
    pieces.append(long(variant, "benchmark", "申万31行业等权", "", bench, pd.Series(1.0, index=bench.index), bench))
    return pd.concat(pieces, ignore_index=True)
