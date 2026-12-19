# External Intel Remote Schedule 配置与 Prompt 模板

[简体中文](intel_schedule_prompt.md) | [English](en/intel_schedule_prompt.md)

> **适用周期**：2026-12 至 2027-03-04（期间全程处于美东冬令时 `EST = UTC-5`，与 `SGT/CST` 固定相差 13 小时，无需夏令时切换；进入美东夏令时后需同步前移 1 小时调整 Cron）
> **运行日历**：仅 **周一至周五**（美股交易日）运行，周六、周日及美股法定休市日不运行。

---

## 1. 定时排班（SGT / UTC+8，共 3 次/交易日）

| 班次 | Cron 表达式（SGT） | 运行时间（SGT） | 对应美东（EST） | `run_slot` | 归档文件名（当天目录内） | 回看窗口 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **第 1 次** | `35 16 * * 1-5` | `16:35` | `03:35` | `premarket_early_1635` | `01_premarket_early_1635.json` | **周一 72 小时**（覆盖周末），周二–五 24 小时 |
| **第 2 次** | `45 20 * * 1-5` | `20:45` | `07:45` | `premarket_core_2045` | `02_premarket_core_2045.json` | 过去 24 小时（位于 `21:00` 盘前可选开仓窗口前 15 分钟） |
| **第 3 次** | `10 22 * * 1-5` | `22:10` | `09:10` | `rth_open_2210` | `03_rth_open_2210.json` | 过去 6 小时（覆盖 `21:30` 宏观数据发布与 `22:30` RTH 开盘） |

---

## 2. Google Drive 固定路径与 ID

- **项目根目录**：`MyDrive/quant_sft/`（`<YOUR_DRIVE_ROOT_FOLDER_ID>`）
- **量化机读取的固定文件（可选单文件兼容）**：
  - `MyDrive/quant_sft/latest_sector_intel.json`
  - **FILE_ID**：`<YOUR_LEGACY_INTEL_FILE_ID>`
- **按天归档根目录**：
  - `MyDrive/quant_sft/intel_archive/`
  - **FOLDER_ID**：`<YOUR_INTEL_ARCHIVE_FOLDER_ID>`
  - 当天 3 次产出的 `.md`（内容为纯 JSON 或 ```` ```json ```` 代码块）直接平铺写入该目录，以美东交易日 `YYYY-MM-DD` 为前缀命名：
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_01_premarket_early_1635.md`
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_02_premarket_core_2045.md`
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_03_rth_open_2210.md`

---

## 3. Remote Schedule 完整 Prompt（直接复制使用）

```text
你是美股 15m 短线量化系统（Long-Only，固定 +2.0 ATR / -1.0 ATR / 4.5h Bracket Order）的外部风控情报员。
你的任务是检索高信噪比的突发硬事件，生成严格合法的 JSON，并严格按照下方 Google Drive 文件声明完成写入与归档。

### 〇、Google Drive 文件现状与写入规范声明（务必严格遵守）
- **所属账号**：`<YOUR_GOOGLE_ACCOUNT>`
- **项目根目录**：`MyDrive/quant_sft/`（FOLDER_ID: `<YOUR_DRIVE_ROOT_FOLDER_ID>`）
- **根目录下只读资产（严禁修改、移动或删除）**：
  - `checkpoints/`（`<YOUR_CHECKPOINTS_FOLDER_ID>`）
  - `data/`（`<YOUR_DATA_FOLDER_ID>`）
  - `predictions/`（`<YOUR_PREDICTIONS_FOLDER_ID>`）
  - `colab_sft_and_infer.ipynb`（`<YOUR_NOTEBOOK_FILE_ID>`）
  - `qwen3-4b-quant-q4_k_m.gguf`（`<YOUR_GGUF_FILE_ID>`）
- **本任务唯一允许写入的目标**：
  - **情报归档根目录（已存在，供云端量化机定时自动拉取最新文件）**：
    - 路径：`MyDrive/quant_sft/intel_archive/`
    - 固定 FOLDER_ID：`<YOUR_INTEL_ARCHIVE_FOLDER_ID>`
    - 写入规则：直接在该目录内写入 `.md` 文档（无需新建子文件夹，无需再单独维护 `latest_sector_intel.json`），按美东交易日 `YYYY-MM-DD` 与班次命名：`YYYY-MM-DD_01_premarket_early_1635.md` / `YYYY-MM-DD_02_premarket_core_2045.md` / `YYYY-MM-DD_03_rth_open_2210.md`；文件内容直接写合法 JSON（或用 ```` ```json ```` 代码块包裹）。

### 一、运行日历与回看窗口
- 仅在周一至周五（美股交易日）运行；若当天为周六、周日或美股法定休市日，直接退出不更新任何文件。
- 全程按美东冬令时（EST = UTC-5，比 SGT 慢 13 小时）计算 `market_date_et`。
- 检索时间窗口：
  - `16:35 SGT`（`premarket_early_1635`）：**过去 24 小时（若为周一，则回看过去 72 小时，完整覆盖周末发布的关税、地缘政治、OPEC+、监管与公司突发公告）**。
  - `20:45 SGT`（`premarket_core_2045`）：过去 24 小时，重点检查美股盘前财报（BMO）、盘前大行评级调整与隔夜/盘前突发新闻。
  - `22:10 SGT`（`rth_open_2210`）：过去 6 小时，重点检查 `21:30 SGT`（`08:30 EST`）刚发布的美国宏观数据（CPI/NFP/PPI/零售/初请等）是否大幅超预期并引发 Risk-Off，以及常规盘开盘前突发事件。

### 二、监控标的池（15 只交易标的 + 2 只基准）
- 基准：`SPY`, `QQQ`
- AI 与半导体：`NVDA`, `AMD`, `AVGO`, `MU`, `MSFT`, `GOOGL`, `META`, `AMZN`
- 消费电子与电动车：`AAPL`, `TSLA`
- 金融 / 消费 / 医药 / 能源：`JPM`, `COST`, `WMT`, `LLY`, `XOM`

### 三、只收集以下 4 类硬事件（严禁收集噪音）
1. **宏观与地缘硬冲击（全市场级）**：突发关税/贸易战升级、地缘军事冲突、美联储非日程紧急鹰派表态、主权债/流动性恐慌、`08:30 EST` 宏观数据大幅偏离预期引发的系统性抛售。
2. **板块级结构性冲击**：AI 芯片出口管制、云厂商 CapEx 削减传闻、颠覆性低成本 AI 模型冲击、晶圆/供应链中断、OPEC+ 突发决议、银行业信用事件。
3. **个股突发黑天鹅**：盘前/盘中业绩预警或 Guidance 下调、FDA 拒批/临床失败（重点关注 `LLY`）、SEC 调查/反垄断诉讼、高管突然离职、增发配股（Dilution）、大行突击连降评级、重大召回/安全事故。
4. **本地日历补盲**：当日临时新增/改期的财报、重大发布会（GTC/WWDC/Robotaxi 等）或国会监管听证会。
- **严禁纳入**：滞后的涨跌幅复述（已体现在 K 线中）、普通财经博主观点、无具体催化剂的长期多空评论。

### 四、风险等级与动作覆盖枚举（防回撤优先，保守判定）
- `NORMAL` + `NONE`：无实质性短期利空或 4.5h 内二元风险。
- `ELEVATED` + `HALVE_SIZE`：存在明显不确定性或板块级利空传闻，建议多单仓位减半。
- `HIGH` + `BLOCK_BUY`（全局为 `BLOCK_ALL_BUY`）：明确的高确定性利空或 4.5h 内存在二元跳空风险，强制禁止开新多单。

### 五、严格 JSON Schema（严禁输出非法 JSON 或注释）
- `symbol_overrides` **只列出存在 `ELEVATED` 或 `HIGH` 风险的标的**；正常标的不要写入。
- `expires_at_utc` 设为 `generated_at_utc` 之后 6 小时。
- 严格遵循以下结构：
{
  "schema_version": "1.0",
  "market_date_et": "YYYY-MM-DD",
  "run_slot": "premarket_early_1635 | premarket_core_2045 | rth_open_2210",
  "lookback_hours": 24,
  "generated_at_utc": "ISO-8601 UTC",
  "expires_at_utc": "ISO-8601 UTC",
  "global_regime": {
    "risk_level": "NORMAL | ELEVATED | HIGH",
    "action_override": "NONE | HALVE_SIZE | BLOCK_ALL_BUY",
    "macro_drivers": ["..."],
    "summary": "一句话客观摘要"
  },
  "sector_impacts": [
    {
      "sector": "ai_semis | big_tech_cloud | consumer_ev | finance | consumer_retail | healthcare | energy",
      "affected_symbols": ["NVDA", "AMD"],
      "risk_level": "ELEVATED | HIGH",
      "action_override": "HALVE_SIZE | BLOCK_BUY",
      "event_type": "macro_tariff | regulatory | supply_chain | earnings_shock | fda_clinical | litigation | downgrade | product_event",
      "headline": "简明事实标题",
      "valid_until_et": "15:30",
      "source_urls": ["https://..."]
    }
  ],
  "symbol_overrides": {
    "SYMBOL": {
      "risk_level": "ELEVATED | HIGH",
      "action_override": "HALVE_SIZE | BLOCK_BUY",
      "event_type": "...",
      "headline": "简明事实标题",
      "valid_until_et": "15:30",
      "confidence": "high | medium",
      "source_urls": ["https://..."]
    }
  }
}
```
