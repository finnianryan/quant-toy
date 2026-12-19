# Quant Toy — 系统实现原理与架构设计

[简体中文](ARCHITECTURE.md) | [English](en/ARCHITECTURE.md)

本文档从策略思想、数学建模、双模型协同机制、外部事件风控到确定性执行层，完整阐述 **Quant Toy（量化小玩具）** 的系统实现原理。

---

## 1. 核心设计哲学：为何不采用“纯 LLM 独立决策”？

在构建本系统的离线实验（Stage 4–6）中，我们验证了以下核心结论：
- **小参数 LLM（4B）独立下单的局限性**：对连续数值型统计边界不够敏感，在全量无抽样连续 K 线流中容易产生过多噪音信号（`Qwen3-4B` 独立 `A-only` 在测试集前 `15,000` 根连续 K 线上的复利收益为 `-0.70%`、年化夏普比率为 `-1.982`）。
- **传统树模型（LightGBM + Logistic）的优势与不足**：擅长在 42 维结构化表格特征中估计三分类条件概率并筛选出高期望候选（`Tree Baseline A` 复利收益 `+1.61%`、年化夏普比率 `+5.393`），但对近 10 根 K 线影线结构与局部假突破形态的仓位调节弹性相对有限。
- **双模型协同的增益效应**：当以 **Tree(A) 作为主选股骨架**、用 **微调后的 `Qwen3-4B` 做动态仓位缩放（`BUY → 5%` / `SKIP → 3%`）** 时，系统在以小幅让渡绝对收益（`+1.61% → +1.40%`）为代价的前提下，将**最大回撤降低 35%**（`-0.20% → -0.13%`），年化夏普比率提升至 **`+6.202`**，盈亏因子（Profit Factor）升至 **`1.150`**（注：该年化指标基于 Test 集前 `15,000` 根连续 K 线的短周期样本折算，用于同口径横向对比）。

因此，系统的首要原则是 **明确的能力边界与分层职责**：
1. **树模型负责“筛选机会”**（结构化特征条件概率估计）；
2. **微调 LLM 负责“识别盘面形态并调节仓位”**（多维度盘面语义理解与保守降仓）；
3. **外部事件情报层负责“监测突发利空与事件风控”**（盘前结构化风险事件否决或降仓）；
4. **确定性 Python 引擎负责“仓位计算、挂出括号委托单（Bracket Order）与硬风控熔断”**（不将资金管理与风控权限交由概率生成的 LLM）。

---

## 2. 标的池、基准分离与交易时段

所有核心参数集中定义于 [config.py](../config.py)：

- **全局基准（仅作特征与双基准 CAPM 参考，永不下单）**：`SPY`, `QQQ`
- **交易标的（15 只高流动性美股龙头）**：
  - 科技与半导体（基准偏 `QQQ`）：`AAPL`, `MSFT`, `NVDA`, `AMZN`, `META`, `GOOGL`, `AMD`, `AVGO`, `MU`, `TSLA`, `COST`
  - 金融、消费、医疗、能源（基准偏 `SPY`）：`JPM`, `WMT`, `LLY`, `XOM`
- **交易时段（代码内部严格锚定 `America/New_York`，通过 `zoneinfo` 自动适配冬/夏令时）**：
  - 行情采集与保留：`04:00–20:00 ET`（16 小时 / 64 根 `15m` K 线）
  - 常规交易时段（RTH）：`09:30–16:00 ET`（默认原生 Bracket Order 仅在 RTH 开仓，可选 `--allow-premarket` 放宽至 `08:00 ET`）
  - 线上模拟盘开新仓窗口：常规盘 `09:30–15:15 ET`（`15:15 ET` 停止新开仓，半日市按交易所日历提前至收盘前 `45` 分钟；离线研究特征覆盖 `08:00–15:30 ET`）
  - 尾盘强平截止：默认常规交易时段（RTH）尾盘 `15:45 ET` 市价清仓（半日市如 `2026-12-24` 自动提前至 `12:45 ET`，同时保留 `EXTENDED_LIMIT` 作为盘后残留持仓的兜底平仓机制），**力求规避隔夜跳空敞口**

---

## 3. 四层协同决策流水线

### 第一层：Tree Calibrator 主选股引擎

源码：[scripts/calibrate_signals.py](../scripts/calibrate_signals.py)、[scripts/export_tree_calibrator.py](../scripts/export_tree_calibrator.py)

1. **三分类概率建模**：直接预测三重障碍法（`Triple Barrier`）的三类结果：
   - `Class 0`: 触发止损 `SL (-1.0 ATR)`
   - `Class 1`: 超时平仓 `TO (18 bars)`
   - `Class 2`: 触发止盈 `TP (+2.0 ATR)`
   - 采用三分类而非二分类的核心原因：将**方向优势**与**单纯高波动率**解耦，防止模型仅仅因为盘前波动大就误判高概率。
2. **双模型融合 + Isotonic 校准**：
   - 在 `Train` 集上做 **5-fold 时序 Purged OOF（带 3 天 Embargo）**；
   - 融合 `70% LightGBM`（`max_depth=5, num_leaves=31, min_child_samples=150, reg_alpha=3.0, reg_lambda=8.0`）与 `30% LogisticRegression`（标准化输入），并经 `IsotonicRegression` 校准输出概率 $(P_{\text{SL}}, P_{\text{TO}}, P_{\text{TP}})$。
   - 模型对比：`blend_70_30` 在 `Val` 集上的 LogLoss（`0.91641`）与 TP AUC（`0.5926`）同时优于单一 LightGBM 与单一 Logistic；在 `Test` 集上 TP AUC 达 `0.6106`。
3. **条件方向胜率与含滑点期望 R-Multiple**：
   - 条件方向胜率（对于 `2:1` 盈亏比，理论盈亏平衡点为 $1/3 \approx 33.3\%$）：
     $$p_{\text{hat}} = \frac{P_{\text{TP}}}{P_{\text{TP}} + P_{\text{SL}}}$$
   - 扣除双边 5 bps 滑点后的期望 R 倍数（Expected R-Multiple）：
     $$E[R] = 2.0 \cdot P_{\text{TP}} - 1.0 \cdot P_{\text{SL}} + \bar{r}_{\text{TO}} \cdot P_{\text{TO}} - \frac{\text{slippage\_pct}}{\text{ATR\%}}$$
4. **硬性前置过滤与评级划分**：
   - 若 `event_risk == "high"`、`ATR% < 0.12%` 或（未开启 `--allow-bearish` 时的）`market_regime == "bearish"`，直接判定为 `NONE`。
   - 其余样本按 `Train OOF` 标定阈值划分 `A / B / C / NONE`（`expected_r_A = -0.08094`，线上执行层**仅取 Grade A** 并按 `expected_r` 降序排队）。
5. **Top 10 核心特征重要性（LightGBM 分裂频次）**：
   - `beta_spy_20d` (1121) > `d1_ema50_dist` (1108) > `beta_qqq_20d` (1097) > `atr14_pct` (1089) > `atr_pct_rank` (1080) > `d1_ema20_dist` (1062) > `bar_of_day` (974) > `pd_low_dist` (905) > `pd_high_dist` (724) > `pm_high_dist` (695)。

---

### 第二层：本地微调 LLM（`Qwen3-4B-Instruct-2507` LoRA）动态仓位调节

源码：[notebooks/colab_sft_and_infer.ipynb](../notebooks/colab_sft_and_infer.ipynb)、[scripts/collect_live_data.py](../scripts/collect_live_data.py)

1. **底座选型**：选用 `Qwen/Qwen3-4B-Instruct-2507`（原生非思考指令版，无 `<think>` 标签推理延迟，数值感知稳定，能够严格遵守短 JSON 输出契约）。
2. **因果自回归 JSON 输出契约**（严格键顺序）：
   ```json
   {
     "analysis": "先给出基于多周期趋势、Alpha、锚点、量能与影线的客观推理",
     "setup_grade": "A | B | C | NONE",
     "action": "BUY | SKIP"
   }
   ```
   将 `analysis` 置于 `setup_grade` 与 `action` 之前，利用自回归生成特性，引导模型先归纳客观盘面依据，再输出评级与操作决策。
3. **Completion-Only Loss 微调**：
   - LoRA（`r=16, alpha=32, dropout=0.05`，覆盖全部 Attention + MLP 投影层，可训练参数占比 `0.8145%`）；
   - 将 System + User Prompt 全部以 `-100` mask，**仅对 Assistant 的 JSON 输出段计算交叉熵 Loss**，避免模型浪费容量背诵固定模板。
4. **线上协同调仓规则与高可用降级**：
   - 仅针对树模型筛选出的 `Grade A` 候选调用本地 `llama-server`（`127.0.0.1:8080`，`Q4_K_M GGUF` 仅 `2.4 GB`，CPU 推理零 API 费用）；
   - `LLM = BUY` → 基础仓位 **`5.0%`** 账户权益；
   - `LLM = SKIP` 或本地 LLM 超时/返回非法 JSON → 自动降级至 **`3.0%`** 保守仓位，确保推理服务故障不会阻塞交易主循环。

---

### 第三层：外部事件情报守卫（Plan A）

源码：[docs/intel_schedule_prompt.md](intel_schedule_prompt.md)、[scripts/collect_live_data.py](../scripts/collect_live_data.py)

传统 K 线与固定财报日历无法感知突发关税、地缘冲突、FDA 拒批、出口管制、高管突发离职等重大基本面事件。系统引入异步外部风控情报层：
- **定时扫描**：每个美股交易日盘前/开盘前自动运行 3 次（美东 `03:35`、`07:45`、`09:10`；周一早班回看 72 小时以覆盖周末信息）；
- **高信噪比约束**：仅允许采集 4 类实质性硬事件（宏观/地缘冲击、板块级结构性冲击、个股突发利空、临时日程补盲），严格排除滞后涨跌复述或主观市场评论；
- **时效与熔断动作**：每份 JSON 强制附带 6 小时有效期 `expires_at_utc`（过期自动失效并回退至 `NORMAL`，防止陈旧利空持续误伤）：
  - `NORMAL / NONE`：仓位乘数 `1.0x`；
  - `ELEVATED / HALVE_SIZE`：仓位乘数 **`0.5x`**（例如 `3.0% × 0.5 = 1.5%`）；
  - `HIGH / BLOCK_BUY`（全局 `BLOCK_ALL_BUY`）：覆写该标的 `event_risk = "high"`，**强制否决，禁止新开多仓**。

---

### 第四层：Python 确定性风控与执行引擎

源码：[scripts/paper_trader.py](../scripts/paper_trader.py)

所有订单生命周期与资金风控均由确定性代码强制执行：

| 风控与执行项 | 规则与实现 |
| :--- | :--- |
| **Paper Trading 安全锁** | 启动前硬编码校验 `config.APCA_PAPER is True`；默认 `--dry-run`，必须显式传入 `--live-paper` 才发单 |
| **括号委托单（Bracket Order）** | 买入同时挂出原生 `+2.0 ATR` 限价（Limit）止盈腿与 `-1.0 ATR` 止损（Stop）腿（整股数下单） |
| **盘口价差保护** | 实时拉取 SIP 买一/卖一报价，若 `spread_bps > 15 bps` 直接跳过，防止滑点侵蚀期望 |
| **数据新鲜度校验** | 排除尚未收盘的进行中 K 线，且若最新完整 K 线滞后超过 `25 分钟` 自动跳过 |
| **仓位上限与互斥** | 同标的持仓/挂单互斥不重复加仓；单标的上限 `15%`；总风险敞口上限 `80%`；最小下单金额 `$100` |
| **单日亏损熔断** | 当日净值相对昨日收盘亏损达到 `-3.0%` 时立即停止开新仓（仅继续管理已有持仓出场） |
| **4.5h 超时与尾盘强平** | 持仓满 `270 分钟`（18 bars）、到达动态强平时间（常规日 `15:45 ET` / 半日市收盘前 `15` 分钟）或检测到跨日残留仓位时，执行两阶段批量撤单并等待占用释放后再平仓 |
| **盘中/盘后安全平仓** | RTH（`09:30–16:00 ET`）走市价单；非 RTH 盘前/盘后自动切换为 `extended_hours=True` 且按买一价折让 `0.4%` 的激进限价单，避免 Alpaca 盘后拒收市价单导致意外隔夜 |

最终单笔仓位公式：
$$\text{target\_pct} = \min\Big(\text{base\_pct}_{\text{LLM}} \times \text{intel\_mult} \times \text{bearish\_mult},\; 15\%\Big)$$

---

## 4. 云端部署与数据飞轮闭环

系统设计为低成本、无人值守运行的云端闭环（参考配置：GCP `c3-standard-4`，4 vCPU + 16 GB RAM，Ubuntu 24.04 LTS）：
1. **交易时段自动启停**：通过云端 Instance Schedule 锚定 `America/New_York`，仅在周一至周五 `03:50–20:20 ET` 开机，休市与周末自动关机大幅节省算力成本。
2. **三项 `systemd` 守护服务**：
   - `llama-quant.service`：本机托管 `qwen3-4b-quant-q4_k_m.gguf`（`127.0.0.1:8080`）；
   - `quant-collector.service`：运行 [scripts/collect_live_data.py](../scripts/collect_live_data.py)，每 15 分钟记录全市场盘面特征、LLM 原始推理与盘口价差，并在 18 根 K 线后自动回填真实 Triple Barrier 盈亏标签，持续沉淀下一代微调数据集（**Data Flywheel**）；
   - `quant-trader.service`：运行 [scripts/paper_trader.py](../scripts/paper_trader.py)，执行模拟盘交易与风控管理。
3. **每日增量备份**：收盘后经 `cron` 运行 [scripts/sync_live_to_drive.py](../scripts/sync_live_to_drive.py)，拉取 Alpaca 实际成交记录并基于 SHA-256 增量同步至 Google Drive（详见 [docs/drive_backup_apps_script.md](drive_backup_apps_script.md)）。
