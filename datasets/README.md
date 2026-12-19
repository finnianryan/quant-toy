# Quant Toy — SFT 微调数据集与样本外预测 (Dataset Card)

[简体中文](README.md) | [English](README_EN.md)

本目录直接提供 **Quant Toy（量化小玩具）** 微调 `Qwen/Qwen3-4B-Instruct-2507` 所使用的完整 **SFT 指令微调数据集**（合计 `22,682` 条）以及 **Stage 6 样本外连续测试集预测结果**（`15,000` 条）。文件采用 `gzip` 高压缩存储，总计仅约 **4.9 MB**，可直接随仓库克隆使用。

> 原始 15m/1d 历史行情来源于 Alpaca SIP（涉及商业行情再分发授权限制），本仓库不直接分发原始行情 Parquet，但已完整开源拉取、日历构建、特征工程与数据集导出脚本，详见 [数据处理与复现指南](../docs/DATA_PIPELINE.md)。

---

## 1. 文件清单

| 文件 | 样本数 | 时间范围（ET） | 压缩体积 | 原始体积 | 用途 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `sft/train_messages.jsonl.gz` | `17,882` | `2023-12-18` → `2025-12-15` | `3.67 MB` | `38.90 MB` | LoRA SFT 训练集（Completion-Only Loss） |
| `sft/val_messages.jsonl.gz` | `2,400` | `2025-12-19` → `2026-06-09` | `0.50 MB` | `5.22 MB` | 微调期 Eval Loss 监控与最佳权重筛选 |
| `sft/test_messages.jsonl.gz` | `2,400` | `2026-06-15` → `2026-12-09` | `0.50 MB` | `5.22 MB` | 样本外 JSON 格式合规率与分类准确率评估 |
| `sft/test_predictions.jsonl.gz` | `15,000` | `2026-06-15` 起连续 K 线 | `0.20 MB` | `5.71 MB` | 微调模型在无抽样连续测试流上的完整输出 |
| `sft/dataset_report.json` | — | — | `12 KB` | `12 KB` | 数据集自动化质检与采样分布报告 |

---

## 2. 防泄露切分与采样配比

- **严格按时间切分 + 3 天 Embargo 隔离带**：`Train`（约 24 个月）→ `3d Embargo` → `Val`（约 6 个月）→ `3d Embargo` → `Test`（约 6 个月），严格防止前视偏差与未来信息泄露。
- **标的覆盖**：全部 `15` 只高流动性美股龙头（`AAPL, MSFT, NVDA, AMZN, META, GOOGL, AMD, AVGO, MU, TSLA, JPM, COST, WMT, LLY, XOM`）；`SPY` 与 `QQQ` 仅作为双基准特征输入，不进入交易样本。
- **最小时间间隔去相关**：同标的相邻 SFT 样本至少间隔 `min_gap = 4` 根 15m K 线（1 小时），避免高度重合 K 线导致过拟合。
- **校准引导清洗（剔除低先验偶然反弹噪音）**：
  - **`BUY`（约 25%）**：必须同时满足 **Train-only 树模型高先验概率（Grade A / B）** 且 **事后真实命中 `+2.0 ATR` 止盈（扣除双边 5 bps 滑点）**；剔除了 `27,839` 条先验极低但偶然反弹的 `is_lucky_noise` 样本。
  - **`SKIP`（约 75%）**：按四大典型亏损/风险场景分层采样，针对性强化模型的回撤控制与风控过滤能力：

| 样本桶（Bucket） | 含义 | Train 数量 | Val 数量 | Test 数量 |
| :--- | :--- | :---: | :---: | :---: |
| `buy_grade_A` | 高先验 A 级且真实止盈的优质买点 | `1,908` | `278` | `312` |
| `buy_grade_B` | 次高先验 B 级且真实止盈的买点 | `2,474` | `322` | `288` |
| `hard_negative` | 看似突破/高分但最终触发 `-1.0 ATR` 止损的诱多陷阱 | `6,075` | `810` | `810` |
| `event_risk` | 4.5h 持仓窗口内覆盖财报（AMC/BMO）或 FOMC/CPI/NFP 事件 | `2,561` | `360` | `360` |
| `regime_or_vol_guard` | 大盘熊市（`bearish`）或波动不足（`ATR% < 0.12%`） | `2,025` | `270` | `270` |
| `chop_or_timeout` | 缺乏优势的震荡/超时行情（Grade C） | `2,839` | `360` | `360` |
| **合计** | **平均约 `532 tokens/条`（`100%` Schema 校验通过）** | **`17,882`** | **`2,400`** | **`2,400`** |

---

## 3. 数据格式与真实样本示例

每行为标准 OpenAI ChatML `{"messages": [system, user, assistant]}` JSON 对象：
- `system`：固定交易角色、Triple Barrier 约束与严格 JSON 键顺序契约。
- `user`：结构化盘面快照，包含 5 大板块（`Meta`、`Higher Timeframe & Dual-Benchmark CAPM`、`Key Anchors & 15m Technicals`、`Recent 10 Bars` 微结构序列、`Macro & Event Risk`）。
- `assistant`：严格键顺序 `("analysis", "setup_grade", "action")` 的因果自回归 JSON（先给基于盘面数值的客观依据，再给评级与动作）。

### 真实样本节选（来自 `train_messages.jsonl.gz`）

**User Prompt：**
```text
### Meta
symbol: GOOGL | sector_bench: QQQ | bar_close: 13:00 ET | session: RTH | bar_of_day: 36/64

### Higher Timeframe & Dual-Benchmark CAPM
1d_ema20_dist: +3.11% | 1d_ema50_dist: +3.53% | 1d_trend: bullish
1h_ema20_dist: +0.36% | 1h_rsi14: 57.9 | 1h_trend: bullish
beta_spy: 0.51 | alpha_spy_4h: +0.11% | alpha_qqq_4h: +0.47% | alpha_qqq_2h: +0.09%

### Key Anchors & 15m Technicals
vwap_dist: -0.01% | pmh_dist: -0.32% | pml_dist: +0.87% | pdh_dist: -1.27% | pdl_dist: +1.32% | gap_vs_pdc: +1.12%
ema9_dist: +0.01% | ema20_dist: +0.04% | rsi14: 52.8 | macd_hist: -0.040% (rising) | bb_pos: 0.49
atr14_pct: 0.37% (min_ok: yes) | tod_rvol: 1.22x | rolling_sharpe: +0.04 | vol_regime: normal

### Recent 10 Bars (ret%, tod_rvol, body, lower_wick, upper_wick)
[+0.36%,1.4x,b0.68,lw0.21,uw0.11] [-0.32%,1.0x,b0.67,lw0.26,uw0.07] ... [+0.10%,1.2x,b0.75,lw0.25,uw0.00]

### Macro & Event Risk
market_regime: bullish (SPY:bullish, QQQ:bullish) | event_risk: low (none)
```

**Assistant Target JSON：**
```json
{"analysis": "1d:bullish/1h:bullish; upper-wick rejection (0.64), below VWAP (-0.01%) — insufficient statistical edge, grade C.", "setup_grade": "C", "action": "SKIP"}
```

---

## 4. 快速解压与加载

### 解压到 `data/processed/`（供训练 Notebook 或评估脚本直接读取）

```python
import gzip, shutil
from pathlib import Path

dst_dir = Path("data/processed")
dst_dir.mkdir(parents=True, exist_ok=True)

for gz_path in Path("datasets/sft").glob("*.jsonl.gz"):
    out_path = dst_dir / gz_path.name[:-3]
    with gzip.open(gz_path, "rb") as fin, open(out_path, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    print(f"Extracted -> {out_path}")
```

### 使用 Python / Hugging Face `datasets` 直接读取（无需手动解压）

```python
from datasets import load_dataset

ds = load_dataset(
    "json",
    data_files={
        "train": "datasets/sft/train_messages.jsonl.gz",
        "validation": "datasets/sft/val_messages.jsonl.gz",
        "test": "datasets/sft/test_messages.jsonl.gz",
    },
)
print(ds)
```
