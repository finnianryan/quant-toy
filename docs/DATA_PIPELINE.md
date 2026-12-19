# Quant Toy — 数据处理方式与脚本全流程复现指南

[简体中文](DATA_PIPELINE.md) | [English](en/DATA_PIPELINE.md)

本文档详细说明本项目的 **数据来源、防泄露工程规范、42 维特征计算、Triple Barrier 标注、SFT 数据集清洗**，以及每个脚本的职责与运行方式。

---

## 1. 全流水线脚本总览

| 阶段 | 脚本 / 文件 | 核心职责 | 主要产出 |
| :---: | :--- | :--- | :--- |
| **Stage 0** | [scripts/test_alpaca.py](../scripts/test_alpaca.py) | 校验 `.env` 与 Alpaca API 连通性、账户净值与权限 | 终端状态报告 |
| **Stage 1** | [scripts/fetch_history.py](../scripts/fetch_history.py) | 拉取 17 只标的（2 基准 + 15 交易股）3 年 `15m` + `1d` Alpaca SIP 行情 | `data/raw/{SYM}_15m.parquet`<br>`data/raw/{SYM}_1d.parquet` |
| **Stage 2** | [scripts/build_events.py](../scripts/build_events.py) | 构建 15 只个股真实历史财报（精确到 `AMC/BMO`）与 `FOMC/CPI/NFP` 宏观日历 | `data/events/earnings_calendar.parquet`<br>`data/events/macro_calendar.parquet` |
| **Stage 3** | [scripts/build_features.py](../scripts/build_features.py) | 15m 标准网格对齐、多周期特征计算、事件风险映射、含 5 bps 滑点 Triple Barrier 标注 | `data/features/all_bars_labeled.parquet` |
| **Stage 4** | [scripts/calibrate_signals.py](../scripts/calibrate_signals.py) | Train-only 5-fold Purged OOF 三分类校准、等级阈值标定与树模型连续回测 | `data/features/all_bars_calibrated.parquet`<br>`data/calibration/grade_kelly_map.json`<br>`data/calibration/calibration_report.json` |
| **Stage 4b** | [scripts/build_dataset.py](../scripts/build_dataset.py) | 校准引导清洗导出 25%/75% SFT JSONL 与无抽样连续时序回测流 | `data/processed/{train,val,test}_messages.jsonl`<br>`data/processed/{val,test}_stream.*` |
| **Stage 5** | [notebooks/colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb) | Colab GPU 完成 `Qwen3-4B-Instruct-2507` LoRA SFT、权重合并与 vLLM 批量推理 | `best_lora/`、`test_predictions.jsonl` |
| **Stage 6** | [scripts/eval_llm_backtest.py](../scripts/eval_llm_backtest.py) | 将 LLM 连续预测与 Tree Baseline 放在同一无重叠回测引擎下对比 | `data/calibration/llm_eval_report.json` |
| **Stage 7a** | [scripts/collect_live_data.py](../scripts/collect_live_data.py) | 线上 15m 实时采集行情/价差/外部情报/LLM 推理，18 bar 后自动回填标签 | `data/live_collection/*_{signals,labeled}.jsonl` |
| **Stage 7b** | [scripts/export_tree_calibrator.py](../scripts/export_tree_calibrator.py) | 导出轻量 `tree_calibrator.joblib` 并验证 Test 集与离线结果完全一致 | `data/calibration/tree_calibrator.joblib` |
| **Stage 7c** | [scripts/paper_trader.py](../scripts/paper_trader.py) | Alpaca Paper Trading 模拟盘自动执行与硬风控守护进程 | `data/live_collection/*_trades.jsonl` |
| **Backup** | [scripts/sync_live_to_drive.py](../scripts/sync_live_to_drive.py) | 拉取 Alpaca 模拟盘成交 `*_fills.jsonl` 并按 SHA-256 增量备份至 Google Drive | `data/live_collection/*_fills.jsonl` |

---

## 2. 金融时序防泄露 5 大工程铁律

量化建模最常见的失效根源是前视偏差（Look-ahead Bias）与数据泄露。本流水线在代码层强制落实以下 5 项约束：

1. **半日市过滤（Half-Day Filtering）**：
   - 在 `build_features.py` 中，通过 `SPY` 当日 RTH K 线数量（`>= 20`）以及 `13:00–16:00 ET` 成交量占比（`>= 5%`）自动剔除感恩节次日、圣诞前夜等提前收盘的半日市，防止 Triple Barrier 持仓窗口跨日失真。
   - 实时盘中运行传入 `include_today=True`，确保尚未收盘的当前交易日不会被误剔除。
2. **严格按 `bar_close_time` 对齐多周期**：
   - 日线特征（`1d EMA20/50`、`PDH/PDL/PDC`、`20d Beta`）全部使用**前一个完整交易日（T-1）**的数据，绝不引用当日收盘价；
   - 小时线（`1h`）基于 `09:30 ET` 偏移聚合，并通过 `merge_asof(..., direction="backward")` 严格对齐到**已经收盘的上一根完整 1h K 线**（`h1_bar_close_time <= m15_bar_close_time`）。
3. **日内网格前向填充不跨夜**：
   - 每个有效交易日构建标准 `64` 槽位 `15m` 网格（`04:00–19:45 ET`）；盘前/盘后低流动性空槽位仅在同一交易日内 `groupby("date_et").ffill()`，且填充槽位成交量强制记为 `0`，绝不把昨日收盘价延续成伪造的盘前波动。
4. **严格时间切分 + 3 天 Embargo 隔离带**：
   - 全量 `344,022` 行入场窗口样本按时间严格划分为：`Train`（`67%`，约 24 个月，`229,555` 行）→ `3d Embargo` → `Val`（`16%`，约 6 个月，`54,214` 行）→ `3d Embargo` → `Test`（`17%`，约 6 个月，`57,471` 行）（另有 `2,782` 行位于两段 3 日 Embargo 隔离带内，已剔除不参与训练与评估）。
5. **Train-Only 5-Fold Purged OOF 校准**：
   - 树模型参数、标准化器（`StandardScaler`）、Isotonic 校准器、以及 Grade `A/B/C/NONE` 阈值**全部严格只在 `Train` 集上拟合**；交叉验证时每个验证折前后均剥离 `embargo_days = 3` 天，防止相邻交易日动量重叠造成样本内虚高。

---

## 3. 42 维特征工程体系（`build_features.py`）

最终输入树校准器与格式化为 LLM Prompt 的特征涵盖 6 大维度：

1. **多周期趋势（Higher Timeframe）**：
   - `1d`：`d1_ema20_dist`、`d1_ema50_dist`、`d1_trend`（`bullish / neutral / bearish`）
   - `1h`：`h1_ema20_dist`、`h1_rsi14`、`h1_trend`
2. **双基准 CAPM 相对强弱**：
   - 滚动 20 日 `beta_spy_20d`、`beta_qqq_20d`；
   - 4 小时（16 bar）和 2 小时（8 bar）相对大盘/板块基准的超额收益：`alpha_spy_16bar`、`alpha_qqq_16bar`、`sector_alpha_16bar`、`sector_alpha_8bar`。
3. **关键日内价格锚点（Key Anchors）**：
   - 日内滚动 `vwap_dist`（盘中均价距离）；
   - 盘前高低点距离 `pm_high_dist`、`pm_low_dist`（动态跟踪盘前区间，无前视）；
   - 昨日高低点与跳空：`pd_high_dist`、`pd_low_dist`、`ret_from_pd_close`。
4. **15m 技术指标、时段相对量能与波动状态**：
   - 动量与均值回归：`ema9_dist`、`ema20_dist`、`rsi14`、`macd_hist_pct`、`macd_rising`、`bb_pos`；
   - **Time-of-Day RVOL（`tod_rvol_20` / `tod_rvol_3bar_mean`）**：与过去 20 个交易日**同一 15 分钟时刻**的成交量中位数/均值对比，有效消除美股开盘放量、午盘缩量的 U 型日内周期偏差；
   - 波动与风险收益：`atr14_pct`（RTH 口径防盘前噪音污染）、`atr_pct_rank`、`vol_regime`、`rolling_sharpe_20`（去隔夜跳空的纯日内滚动夏普）、`bar_of_day`、`is_rth`。
5. **K 线微结构与近 10 根形态序列**：
   - 单根特征：`bar_ret_pct`、`body_ratio`、`upper_wick_ratio`、`lower_wick_ratio`、`close_pos`、`lower_wick_3bar_max`、`upper_wick_3bar_max`；
   - 专供 LLM 阅读的紧凑序列 `recent_10_bars`：形如 `[+0.36%,1.4x,b0.68,lw0.21,uw0.11]`，帮助模型直观捕捉长上影滞涨与长下影承接。
6. **大盘环境与真实事件日历（`build_events.py`）**：
   - `spy_regime`、`qqq_regime`、`market_regime`；
   - `event_risk`（`low / high`）与 `event_detail`：整合 3 年 **193 条真实个股财报**（区分盘前 BMO / 盘后 AMC）与 **99 条宏观数据发布**（37 次 NFP + 37 次 CPI + 25 次 FOMC）。只要未来 4.5h 持仓窗口覆盖任一高危事件，立即标记 `event_risk = "high"`。

---

## 4. 含摩擦成本的 Triple Barrier 标注

对于每个位于开仓窗口（`08:00–15:30 ET`）的样本：
- 设定入场价 `entry = close`，止盈目标 `tp = entry + 2.0 * ATR14`，止损线 `sl = entry - 1.0 * ATR14`；
- 在未来最多 `18` 根 15m K 线（`4.5 小时`，最晚至当日 `20:00 ET` 截断）内逐根扫描最高价/最低价：
  - 若同根 K 线同时触及 TP 与 SL，按**最保守原则优先判定为 SL（`-1`）**；
  - 优先触及 TP 记 `+1`，优先触及 SL 记 `-1`，18 根内均未触发则按第 18 根收盘价计为超时平仓 `0`；
- **全口径扣除双边 5 bps 滑点摩擦**：所有收益计算 `net_ret = gross_ret - 0.0005`，并标记 `passes_min_atr = (atr14_pct >= 0.12%)`。

---

## 5. SFT 微调数据集构建逻辑（`build_dataset.py`）

为了避免 LLM 学习到“过度交易”或“将偶然反弹视作有效信号”的偏差模式，我们采用 **校准引导清洗 + 分层难负样本采样**：
- **剔除运气噪音（`is_lucky_noise`）**：先验树模型打分极低但事后偶然触及 TP 的 `27,839` 条样本直接丢弃，不作为正面训练样本。
- **正样本 `BUY`（约 25%）**：仅保留树模型高先验（`Grade A/B`）且真实止盈（`label == +1`）的高质量样本。
- **负样本 `SKIP`（约 75%）**：按 4 类高价值风控场景配比抽样：
  1. `hard_negative`（约占 SKIP 45%）：看似强势/高分但随后触及止损的假突破陷阱；
  2. `event_risk`（约 19%）：财报或 FOMC/CPI/NFP 窗口；
  3. `regime_or_vol_guard`（约 15%）：大盘走熊或低波动窄幅行情；
  4. `chop_or_timeout`（约 21%）：Grade C 缺乏统计优势的震荡行情。
- **去重与防重叠**：同标的任意两条 SFT 样本至少间隔 `min_gap = 4` 根 K 线（1 小时）。
- **同时导出全量连续回测流**：`val_stream`（54,214 条）与 `test_stream`（57,471 条）**不做任何抽样与打乱**，确保 Stage 6 回测完全贴合真实连续交易环境。

---

## 6. LoRA 微调与 GGUF 量化复现步骤

1. **云端微调与推理**：打开 [notebooks/colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb)（推荐 Colab A100 或 L4 GPU），准备 `train_messages.jsonl` / `val_messages.jsonl` / `test_messages.jsonl`（可直接从本仓库 [datasets/sft/](../datasets/sft/) 解压获取），按 Cell 1–9 依次执行即可产出 `best_lora/`、合并后的完整权重 `/content/merged_model` 以及样本外预测 `test_predictions.jsonl`。
2. **导出 CPU 部署用 `Q4_K_M` GGUF**：将合并后的 `/content/merged_model` 通过 `llama.cpp` 转换为轻量量化文件：
   ```bash
   git clone https://github.com/ggml-org/llama.cpp.git
   cd llama.cpp
   cmake -B build -DGGML_NATIVE=ON && cmake --build build --config Release -j

   # 1. Hugging Face Safetensors -> F16 GGUF
   python convert_hf_to_gguf.py /content/merged_model --outfile qwen3-4b-quant-f16.gguf --outtype f16

   # 2. F16 -> Q4_K_M (~2.4 GB)
   ./build/bin/llama-quantize qwen3-4b-quant-f16.gguf qwen3-4b-quant-q4_k_m.gguf Q4_K_M
   ```
3. **本地同口径回测评估**：将 `test_predictions.jsonl` 放回 `data/processed/`，执行：
   ```bash
   python scripts/eval_llm_backtest.py
   ```
