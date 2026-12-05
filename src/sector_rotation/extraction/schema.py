"""LLM 输出的 JSON 结构（extract_v3：推荐带所属策略/组合名）；缺失值填 null，不得补造。

外发日期不由 LLM 判断，取研报库记录的上架时间；doc_date 为研报落款日，仅用于比对。
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class Pick(BaseModel):
    strategy: str | None = Field(
        description="该推荐所属的策略或组合名，逐字取自原文，如'景气度估值策略'；全文只有一个组合时为 null"
    )
    industry_raw: str = Field(description="研报原文中的行业名，不做改写")
    rank: int | None = Field(description="原文给出的排名，1 为最推荐；未给出为 null")
    weight: float | None = Field(description="原文给出的权重或分数；未给出为 null")
    direction: Literal["overweight", "neutral", "underweight"] = Field(
        description="超配/标配/低配"
    )
    instrument_code: str | None = Field(description="原文给出的对应 ETF 或指数代码，如 512480")
    instrument_name: str | None = Field(description="原文给出的对应 ETF 或指数名称")
    evidence: str = Field(description="支持该条推荐的原文摘录，逐字复制")
    page: int = Field(description="证据所在页码，取自'=== 第N页 ==='标记")
    confidence: float = Field(ge=0, le=1)


class Universe(BaseModel):
    taxonomy: Literal["sw_l1", "sw_l2", "citic_l1", "citic_l2", "etf", "other"] | None = Field(
        description="选股/选行业的样本池体系：申万一级/二级、中信一级/二级、ETF 池或其他"
    )
    size: int | None = Field(description="样本池中的行业或标的数量，如 30、31")
    description: str | None = Field(description="原文对样本池的描述，如'剔除综合后的 29 个中信一级行业'")


class Extraction(BaseModel):
    is_rotation_report: bool = Field(description="是否给出本期行业或 ETF 配置建议")
    broker: str | None
    doc_date: date | None = Field(description="研报正文落款日期")
    signal_date: date | None = Field(description="信号或数据截止日，如'截至 2026-10-31'")
    rebalance_frequency: Literal["weekly", "biweekly", "monthly", "quarterly", "other"] | None
    holding_start: date | None = Field(description="本期推荐持有区间起点")
    holding_end: date | None = Field(description="本期推荐持有区间终点")
    period: str | None = Field(description="原文的推荐适用周期，如'2026年12月'或'下周'")
    universe: Universe
    weight_type: Literal["percent", "score", "rank_only", "none"] = Field(
        description="percent=配置比例, score=打分, rank_only=仅排序, none=仅给集合"
    )
    picks: list[Pick]
