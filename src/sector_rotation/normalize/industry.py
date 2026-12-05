"""按人工维护的映射表把原始行业名映射到申万一级；未命中的名称给出候选，人工确认后再入表。

固定规则：去掉“行业/板块”后缀再查表；1:n 映射等权拆分；主题词（theme）单列，不归入一级行业。
"""

import difflib

import pandas as pd


def load_map(path):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table.drop_duplicates(["raw_name", "canonical_industry", "valid_from", "valid_to"])


def lookup(raw, on_date, table):
    """返回 (申万一级行业列表, mapping_type)；未命中为 ([], 'unmapped')。"""
    name = raw.strip().removesuffix("行业").removesuffix("板块")
    day = str(on_date)
    rows = table[
        (table.raw_name == name)
        & ((table.valid_from == "") | (table.valid_from <= day))
        & ((table.valid_to == "") | (table.valid_to >= day))
    ]
    if rows.empty:
        return [], "unmapped"
    row = rows.iloc[0]
    return [x for x in row.canonical_industry.split("|") if x], row.mapping_type


def candidates(raw, table):
    names = table.raw_name.unique().tolist()
    return difflib.get_close_matches(raw, names, n=3, cutoff=0.4)
