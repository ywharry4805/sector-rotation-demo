# 券商行业轮动研报追踪

[English](README.md) | 中文

把券商行业轮动周报/月报转成结构化推荐，回测并比较各家观点。

## 展示看板

```bash
uv run --extra dashboard streamlit run demo/app.py
```

只读 `demo/data/` 里的聚合结果，不需要密钥。页面顶部可切换中英文（也可在网址后加 `?lang=zh`）。

## 方法

```mermaid
flowchart TD
    A["研报文件（PDF / XLSX）"] --> B["解析<br/>PyMuPDF 文本与表格 + OCR"]
    B --> C["LLM 抽取<br/>两个模型各 3 次，逐次缓存"]
    C --> D["评估<br/>一致性检验 + 策略级共识"]
    D --> E["行业映射<br/>成分股 → 申万一级"]
    M["Tushare<br/>行情与指数成分"] --> E
    M --> F
    E --> L["DuckDB"]
    L --> F["分析<br/>回测、单期超额、相似度、因子暴露"]
    F --> G["Streamlit 看板"]
    R["人工复核<br/>策略归并"] -.-> F
```

- **抽取可靠性：** 同一篇研报 6 次请求，按行业集合的 Jaccard 判断是否一致；推荐需至少 3 次抽到。
- **行业映射：** ETF 与指数按成分股归属申万一级；第一大行业占比低于 35% 的视为宽基，不计行业观点。
- **回测：** 外发后下一交易日开盘买入，周频持有 7 天、月频一个月；基准为中证800全收益。
- **单期超额：** 每条信号与同一持有期的基准比较，按买入周重抽样给出 95% 区间。

## 结果（展示样本）

8 家券商、213 篇研报、313 期信号：平均单期超额 -0.07%，胜率 52.4%，95% 区间 -0.61% ~ 0.47%。
**区间包含 0，现有数据不能说明这些推荐跑赢了基准。**

券商选取规则：清单系列完整、且有行业推荐信号的券商中，研报数最多的 8 家（同数按信号期数），与收益表现无关。

## 局限

- 样本只有约 7 个月；未计交易成本。
- 行业成分股用当前时点，未按研报日期回溯。
- LLM 抽取结果未做人工抽检；部分推荐标的取不到行情。

## 仓库内容

| 路径 | 内容 |
|---|---|
| `src/sector_rotation/` | 解析、抽取、评估、映射、回测、看板 |
| `demo/` | 展示看板与聚合数据 |
| `tests/` | 离线测试：`uv run --extra dashboard --extra backtest pytest -q` |

本仓库**不含**研报原文、逐篇抽取结果、行情数据和研报获取工具。跑完整流程需自备研报，放在 `data/raw_pdf/pdfs/{docid}.pdf`，
并提供 `data/raw_pdf/catalog.json`：

```json
{"reports": {"1": {"docid": "1", "title": "标题", "broker": "券商", "status": "downloaded",
                   "source_url": "", "list_datetime_raw": "2026年11月01日 09:00", "sha256": ""}}}
```

系列信息从 `data/crawl_runs/candidates.csv`（列 `source_report_id`、`系列名`）读取；另需 `.env`（见 `.env.example`）。
之后依次运行 `rotation parse / extract / evaluate --docid ... / load / factors / backtest`。

仅为研究与工程展示，不构成投资建议。

## 许可

代码采用 [MIT License](LICENSE)。许可不包括 `demo/data/` 里的聚合结果，它们源自第三方研报和行情数据。
