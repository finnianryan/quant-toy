# Quant Toy

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-green.svg)](requirements.txt)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen3--4B--Instruct--2507-purple.svg)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Trading Mode](https://img.shields.io/badge/Execution-Alpaca_Paper_Trading-orange.svg)](scripts/paper_trader.py)

一套面向美股 `15m` 短线的 **Long-Only（只做多）端到端量化研究、LLM 微调协同决策与 Alpaca Paper Trading 自动执行系统**。

核心思路：**绝不让小参数 LLM 盲猜仓位或独自扛单**，而是将任务拆解为 **「表格树模型主选股 + 本地微调 `Qwen3-4B` 动态调仓 + 外部事件情报防暴雷 + Python 确定性硬风控」** 四层协同架构，在云端服务器上随美股交易时段自动启停，持续运行模拟盘交易与数据飞轮。

> **持续更新说明**：本项目已在 Alpaca Paper Trading 正式上线运行，**作者后续会在 [reports/LIVE_PERFORMANCE_REPORT.md](reports/LIVE_PERFORMANCE_REPORT.md) 中持续同步更新最新交易数据与阶段成绩**；量化后的 `Qwen3-4B` 模型（`qwen3-4b-quant-q4_k_m.gguf`）已提供 **[Google Drive 直接下载](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)**（后续亦可镜像至 Hugging Face）。

---

## 开源内容导航

| 模块 | 内容说明 | 直达入口 |
| :--- | :--- | :--- |
| **1. 系统实现原理** | 分层决策架构、数学公式、Tree+LLM 协同逻辑、风控边界与云端闭环 | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)（深度技术版）<br>[docs/TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md)（通俗导读版） |
| **2. 数据处理与脚本** | 3 年 SIP 行情拉取、真实财报/宏观日历、42 维抗污染特征、Triple Barrier、Purged OOF 校准与全套复现脚本 | [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)<br>[scripts/](scripts/) · [notebooks/colab_sft_and_infer.ipynb](notebooks/colab_sft_and_infer.ipynb) |
| **3. 模型微调数据** | 完整 `22,682` 条 SFT 指令微调数据（`train/val/test`）+ `15,000` 条样本外连续预测（已 gzip 打包，共 `4.87 MB`） | [datasets/README.md](datasets/README.md)<br>[datasets/sft/](datasets/sft/) |
| **4. 微调后模型文件** | 内置 `tree_calibrator.joblib`（1 MB）；微调 `Qwen3-4B` 量化 `Q4_K_M GGUF` **[Google Drive 下载](https://drive.google.com/file/d/1s3xmodEWFQrYR3odaGY0ETzMi8uDfboR/view?usp=sharing)** 与本地部署指南 | [models/README.md](models/README.md)<br>[data/calibration/tree_calibrator.joblib](data/calibration/tree_calibrator.joblib) |
| **5. 上线成绩报告** | 离线样本外回测 PK + 线上 Alpaca Paper Trading 实测成绩与逐笔明细（**持续更新**） | [reports/LIVE_PERFORMANCE_REPORT.md](reports/LIVE_PERFORMANCE_REPORT.md) |

---

## 核心架构一览

```text
Alpaca SIP 15m/1d 行情 + 实时盘口报价 (15 只龙头股 + SPY/QQQ 双基准)
        │
        ▼
  抗污染多周期特征工程 (15m + 1h + 1d + 双基准 CAPM Alpha + ToD RVOL + 影线微结构 + 财报/宏观日历)
        │
        ├──► 1. Tree Calibrator (70% LightGBM + 30% Logistic + Isotonic, Train-only Purged OOF)
        │        └─ 主选股引擎：仅取统计期望最高的 Grade A 作为入场候选
        │
        ├──► 2. Fine-Tuned Local LLM (`Qwen3-4B-Instruct-2507` LoRA Q4_K_M @ llama-server)
        │        └─ 动态仓位缩放：LLM=BUY → 5.0% 权益；LLM=SKIP / 异常降级 → 3.0% 权益
        │
        ├──► 3. External Event Intel Guard (盘前定时新闻风控清单, 6h 时效自动降级)
        │        └─ BLOCK_BUY 强制否决；HALVE_SIZE 仓位减半 (0.5x)
        │
        ▼
  4. Python 确定性风控与执行引擎 (Alpaca 原生 Bracket Order: +2.0 ATR TP / -1.0 ATR SL / 4.5h 超时 / 15:45 ET RTH 强平 & 半日市动态适配)
```

---

## 核心成绩速览

### 1. 样本外连续回测对比（Stage 6，Test 前 `15,000` 根连续 K 线，扣除 5 bps 双边滑点）

| 策略配置 | 交易数 | TP 命中率 | 正收益胜率 | 复利总收益 | 最大回撤 | 年化夏普 | Profit Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tree Baseline (Grade A) | 649 | 29.89% | 41.91% | +1.61% | -0.20% | +5.393 | 1.142 |
| Qwen3-4B 独立下单 (A-only) | 265 | 26.79% | 35.85% | -0.70% | -0.99% | -1.982 | 0.858 |
| **Tree(A) + Qwen3-4B 动态仓位 (5%/3%)** | **649** | **29.89%** | **41.91%** | **+1.40%** | **-0.13%** | **+6.202** | **1.150** |
| **Tree(A) & LLM(A)（双 A 共振）** | 92 | **33.70%** | 40.22% | +0.27% | -0.24% | +2.216 | **1.187** |

> 相比纯 Tree(A)，引入微调 `Qwen3-4B` 动态调仓将**最大回撤压低 35%**（`-0.20% → -0.13%`），年化夏普提升至 **`+6.202`**。

### 2. 线上模拟盘成绩（Alpaca Paper Trading，持续更新中）

- **累计实测（`2026-12-16 ～ 2026-12-18`，3 个交易日）**：净值 `$100,000.00 → $100,360.30`（`+0.36%`），区间最大回撤仅 **`-0.081%`**；累计闭环 `33` 笔（22 胜 / 11 负，胜率 **`66.7%`**，实际盈亏比 **`2.90 : 1`**，已清零无持仓）。
- 完整逐笔成交、风控复盘与后续更新记录详见 **[上线成绩报告](reports/LIVE_PERFORMANCE_REPORT.md)** 与 **[12-17~18 阶段日报](reports/daily_report_2026-12-18.md)**。

---

## 项目目录结构

```text
quant-toy/
├── README.md                            # 项目首页与快速上手指南
├── LICENSE                              # Apache-2.0 开源协议
├── .env.example                         # 环境变量模板（复制为 .env 填写密钥）
├── config.py                            # 全局配置：标的池、交易时段、Triple Barrier、风控边界
├── requirements.txt                     # Python 依赖清单
├── docs/
│   ├── ARCHITECTURE.md                  # 系统实现原理深度文档
│   ├── TECHNICAL_OVERVIEW.md            # 系统原理通俗导读
│   ├── DATA_PIPELINE.md                 # 数据处理方式、特征体系与全流程复现指南
│   ├── intel_schedule_prompt.md         # 外部事件情报定时抓取 Prompt 与 JSON Schema
│   └── drive_backup_apps_script.md      # 实盘日志增量备份至 Google Drive 部署指南
├── datasets/
│   ├── README.md                        # SFT 微调数据集 Dataset Card 与加载示例
│   └── sft/                             # 完整微调集 (*.jsonl.gz) + 样本外预测 + 质检报告
├── models/
│   ├── README.md                        # 模型资产说明、训练超参、Hugging Face 托管与部署命令
│   └── HF_MODEL_CARD.md                 # Hugging Face Model Hub 专用卡片
├── reports/
│   ├── LIVE_PERFORMANCE_REPORT.md       # 离线回测 + 线上模拟盘成绩总报告（持续更新）
│   ├── daily_report_2026-12-16.md       # 首期 24h 逐笔复盘日报
│   └── daily_report_2026-12-18.md       # 12-17~18 阶段复盘日报（含全 33 笔闭环）
├── notebooks/
│   └── colab_sft_and_infer.ipynb        # Colab A100/L4 LoRA 微调、合并与 vLLM 批量推理 Notebook
├── scripts/
│   ├── test_alpaca.py                   # Alpaca API 连通性与账户检查
│   ├── fetch_history.py                 # Stage 1: 拉取 3 年 Alpaca SIP 15m + 1d 历史行情
│   ├── build_events.py                  # Stage 2: 构建 15 只个股财报 (AMC/BMO) + FOMC/CPI/NFP 日历
│   ├── build_features.py                # Stage 3: 抗污染多周期特征工程与含滑点 Triple Barrier 标注
│   ├── calibrate_signals.py             # Stage 4: Train-only 5-fold Purged OOF 校准与树回测
│   ├── build_dataset.py                 # Stage 4b: 清洗导出 SFT JSONL 与连续时序回测流
│   ├── eval_llm_backtest.py             # Stage 6: LLM 与 Tree Baseline 同口径连续回测对比
│   ├── export_tree_calibrator.py        # Stage 7b: 导出线上推理用 tree_calibrator.joblib
│   ├── collect_live_data.py             # Stage 7a: 15m 实时行情/情报/LLM 采集与 Triple Barrier 自动回填
│   ├── paper_trader.py                  # Stage 7c: Alpaca Paper Trading 自动执行引擎
│   └── sync_live_to_drive.py            # 实时日志与 Alpaca 实际成交增量备份脚本
└── data/
    ├── events/                          # 已内置 3 年财报与宏观事件日历
    └── calibration/                     # 已内置 tree_calibrator.joblib、凯利映射与评估报告
```

---

## 快速开始

### 1. 安装环境与配置密钥

建议使用 Python 3.11+：

```bash
git clone https://github.com/finnianryan/quant-toy.git
cd quant-toy

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中填入你的 Alpaca Paper Trading API Key（默认锁定 `APCA_PAPER=true`），然后验证连通性：

```bash
python scripts/test_alpaca.py
```

### 2. 离线全流程复现（Stage 1–6）

> 如只想直接复现 LLM 微调，可直接解压 `datasets/sft/*.jsonl.gz` 跳至 Stage 5，详见 [datasets/README.md](datasets/README.md)。

```bash
# Stage 1: 拉取 3 年 Alpaca SIP 15m + 1d 历史行情
python scripts/fetch_history.py

# Stage 2: 构建真实财报与宏观日历
python scripts/build_events.py

# Stage 3: 多周期特征工程与含 5 bps 滑点 Triple Barrier 标注
python scripts/build_features.py

# Stage 4: Train-only 5-fold Purged OOF 校准 + 树模型基准回测
python scripts/calibrate_signals.py

# Stage 4b: 生成 SFT 微调集与全量连续回测流
python scripts/build_dataset.py

# Stage 5: 使用 notebooks/colab_sft_and_infer.ipynb 完成 Qwen3-4B LoRA 微调与推理

# Stage 6: 本地同口径连续回测评估 & 导出线上树校准器
python scripts/eval_llm_backtest.py
python scripts/export_tree_calibrator.py
```

### 3. 本地 / 云端运行 Paper Trading（Stage 7）

先启动本地 `llama-server`（详见 [models/README.md](models/README.md)），或使用 `--tree-only` 纯树模式演练：

```bash
# 1. 单次演练（默认 --dry-run，不实际下单）
python scripts/paper_trader.py --once --dry-run

# 2. 启动实时数据与自动标注飞轮
python scripts/collect_live_data.py --loop

# 3. 正式启动 Alpaca Paper Trading 自动执行循环
python scripts/paper_trader.py --loop --live-paper
```

---

## 安全锁、协议与免责声明

- **Paper Trading 安全锁**：[scripts/paper_trader.py](scripts/paper_trader.py) 硬编码校验 `config.APCA_PAPER` 必须为 `True`，且默认处于 `--dry-run` 模式，必须显式传入 `--live-paper` 才会向 Alpaca Paper 账户发单。
- **开源协议**：本项目代码、文档及微调模型遵循 **[Apache-2.0 License](LICENSE)**（与底座模型 `Qwen/Qwen3-4B-Instruct-2507` 保持一致）。
- **免责声明**：本项目仅为量化交易研究、小参数 LLM 微调实验与模拟盘工程验证，**不构成任何投资建议**。历史回测与模拟盘成绩不代表未来实盘收益，任何据此进行的真实资金交易风险均由使用者自行承担。
