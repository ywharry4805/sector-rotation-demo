"""证据摘录匹配与规则校验（权重和约 100%、排名连续）。"""

import re


def squash(text):
    return re.sub(r"\s+", "", text)


def evidence_matched(evidence, parsed, page):
    """证据去空白后须出现在所标页或相邻页。"""
    target = squash(evidence)
    return any(
        target in squash(p["text"]) for p in parsed["pages"] if abs(p["page"] - page) <= 1
    )


def rule_issues(extraction):
    picks = extraction["picks"]
    issues = []
    weights = [p["weight"] for p in picks if p["weight"] is not None]
    if extraction["weight_type"] == "percent" and weights:
        total = sum(weights)
        if not (abs(total - 100) <= 2 or abs(total - 1) <= 0.02):
            issues.append(f"weight_sum={total:g}")
    ranks = sorted(p["rank"] for p in picks if p["rank"] is not None)
    if ranks and ranks != list(range(1, len(ranks) + 1)):
        issues.append("rank_not_consecutive")
    return issues
