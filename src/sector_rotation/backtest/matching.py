"""策略归并：把不同期研报里写法不同的同一策略合成一条曲线。

登记表 configs/strategy_registry.csv 记录 (券商, 系列, 原文策略名) -> (规范系列, 规范策略名) 及状态：
confirmed（人工确认）、auto（自动归并）、pending（待复核，复核前按独立策略处理）、rejected（人工否决：canonical 列记录被否决的合并对象，两个方向都不再提议）。
有登记的名称不再重新判断，所以扩大历史范围或新增研报时已有策略的编号不会变。

自动判断：同一篇研报里标的明显不同的两个策略一定不同，永不合并（标的几乎一样的是同一策略在不同次抽取里的命名噪声）；其余按三条证据计数——名称相似（≥ 0.8，包含关系也算）、
标的重合（行业集合 Jaccard ≥ 0.5）、双方在各自的研报里都是唯一策略（两个名字轮流出现）。
名称去掉“模型/策略/组合/观点”后缀后完全相同算 2 条；满 2 条自动归并，只有 1 条（名称或标的）进待复核，其余视为不同策略；
更新频率不同（周频 / 月频）的不合并。未标系列的研报只跟同券商其他系列比较，要满 3 条才自动归并。
"""

import re
from difflib import SequenceMatcher

import pandas as pd

from ..config import PATHS

COLUMNS = ["broker", "series", "raw", "canonical_series", "canonical", "status", "evidence"]
NAME_MIN, SET_MIN, SAME_DOC = 0.8, 0.5, 0.8
UNLABELED = "（未标系列）"
DECIDED = ["confirmed", "auto"]


def load():
    path = PATHS["registry"]
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=COLUMNS)


def save(registry):
    registry.sort_values(["broker", "series", "raw"]).to_csv(PATHS["registry"], index=False)


def apply(picks, registry):
    """按登记表写入规范的系列、策略名和策略编号（券商｜系列｜策略）；picks 需带 series_raw / strategy_raw。"""
    rows = registry[registry.status.isin(DECIDED)].set_index(["broker", "series", "raw"])
    target = {k: (r.canonical_series, r.canonical) for k, r in rows.iterrows()}

    def resolve(broker, series, name):
        seen = set()
        while (broker, series, name) in target and (broker, series, name) not in seen:
            seen.add((broker, series, name))
            series, name = target[(broker, series, name)]
        return series, name

    resolved = [resolve(b, s, n) for b, s, n in zip(picks.broker, picks.series_raw, picks.strategy_raw)]
    out = picks.copy()
    out["series"], out["strategy"] = [r[0] for r in resolved], [r[1] for r in resolved]
    out["strategy_id"] = out.broker + "｜" + out.series + "｜" + out.strategy
    return out.drop_duplicates(["docid", "strategy_id", "industry", "raw", "code"]).reset_index(drop=True)


def profile(picks):
    """每个策略（券商, 系列, 名称）的报告集合、行业集合、是否总是报告里唯一的策略、首次外发日。"""
    count = picks.groupby("docid").strategy.nunique()
    rows = {}
    for key, g in picks.groupby(["broker", "series", "strategy"]):
        bydoc = {d: {str(x).replace(" ", "") for x in h.raw} for d, h in g.groupby("docid")}
        rows[key] = {"docs": set(g.docid), "bydoc": bydoc, "sets": {str(x).replace(" ", "") for x in g.raw},
                     "solo": bool((count[list(set(g.docid))] == 1).all()), "first": g.release_date.min(),
                     "freq": set(g.frequency.dropna())}
    return rows


def base(name):
    """去掉末尾的“模型/策略/组合/观点”后比较，AI主题指数轮动 与 AI主题指数轮动模型 算同名。"""
    return re.sub(r"(模型|策略|组合|观点)+$", "", name)


def distinct(a, b):
    """同一篇研报里两个策略的标的明显不同，才是真的两个策略。"""
    return any(len(a["bydoc"][d] & b["bydoc"][d]) / max(len(a["bydoc"][d] | b["bydoc"][d]), 1) < SAME_DOC
               for d in a["docs"] & b["docs"])


def score(a, b):
    """两个策略的证据：名称相似度（完全同名为 1）、标的重合度、是否都是单策略报告。"""
    x, y = a[0][2], b[0][2]
    name = 1.0 if base(x) == base(y) else SequenceMatcher(None, x, y).ratio()
    if x != y and (x in y or y in x):
        name = max(name, 0.85)
    overlap = len(a[1]["sets"] & b[1]["sets"]) / max(len(a[1]["sets"] | b[1]["sets"]), 1)
    return {"name": name, "overlap": overlap, "solo": a[1]["solo"] and b[1]["solo"]}


def propose(picks, registry):
    """为还没有登记的策略名给出归并建议，返回新增的登记行（auto / pending）。

    按报告数从少到多处理：小的并入大的（并列时并入更早出现的）；已登记的规范策略名固定不动。
    """
    applied = apply(picks, registry)
    decided = set(zip(registry.broker, registry.series, registry.raw))
    rejected = {frozenset([(r.broker, r.series, r.raw), (r.broker, r.canonical_series, r.canonical)])
                for r in registry[registry.status == "rejected"].itertuples()}
    new = []
    for broker, g in applied.groupby("broker"):
        info = profile(g)
        todo = {(broker, s, n) for s, n in set(zip(g.series_raw, g.strategy_raw))} - decided
        order = lambda k: (len(info[k]["docs"]), -info[k]["first"].value)  # noqa: E731
        for own in sorted(todo, key=order):
            best = None
            for other, data in info.items():
                if frozenset([own, other]) in rejected:
                    continue
                if other == own or (distinct(info[own], data) and base(own[2]) != base(other[2])):
                    continue  # 只差“模型/策略”后缀的同名策略，同篇里标的不同也按命名噪声处理
                if other[1] != own[1] and own[1] != UNLABELED:
                    continue
                if other in todo and order(other) <= order(own):
                    continue
                if info[own]["freq"] and data["freq"] and not info[own]["freq"] & data["freq"]:
                    continue  # 周频与月频不合并
                s = score((own, info[own]), (other, data))
                count = (s["name"] >= NAME_MIN) + (s["name"] >= 1) + (s["overlap"] >= SET_MIN) + s["solo"]
                if (s["name"] >= NAME_MIN or s["overlap"] >= SET_MIN) and (
                        best is None or (count, s["overlap"]) > best[0]):
                    best = ((count, s["overlap"]), other, s, count)
            if best:
                _, other, s, count = best
                solo = "都是单策略报告" if s["solo"] else "同篇有其他策略"
                new.append({"broker": broker, "series": own[1], "raw": own[2], "canonical_series": other[1],
                            "canonical": other[2],
                            "status": "auto" if count >= (3 if own[1] == UNLABELED else 2) else "pending",
                            "evidence": f"名称相似 {s['name']:.2f}；标的重合 {s['overlap']:.2f}；{solo}"})
                for d, v in info[own]["bydoc"].items():
                    info[other]["bydoc"][d] = info[other]["bydoc"].get(d, set()) | v
                info[other]["docs"] |= info[own]["docs"]
                info[other]["sets"] |= info[own]["sets"]
                info[other]["solo"] &= info[own]["solo"]
                del info[own]
    return chain(pd.DataFrame(new, columns=COLUMNS))


def chain(rows):
    """A 并到 B、B 又（自动）并到 C 时，统一并到 C；待复核的行不参与链式解析。"""
    rows = rows.reset_index(drop=True)
    target = {(r.broker, r.series, r.raw): (r.canonical_series, r.canonical)
              for r in rows.itertuples() if r.status == "auto"}
    for i, r in enumerate(rows.itertuples()):
        cur, seen = (r.canonical_series, r.canonical), set()
        while (r.broker, *cur) in target and (r.broker, *cur) not in seen:
            seen.add((r.broker, *cur))
            cur = target[(r.broker, *cur)]
        rows.loc[i, ["canonical_series", "canonical"]] = cur
    return rows
