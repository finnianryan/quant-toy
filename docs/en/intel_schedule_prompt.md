# External Intel Remote Schedule Configuration & Prompt Template

[简体中文](../intel_schedule_prompt.md) | [English](intel_schedule_prompt.md)

> **Applicable Window**: 2026-12 through 2027-03-04 (entirely within US Eastern Standard Time `EST = UTC-5`, fixed 13-hour offset from `SGT/CST`; shift cron schedules 1 hour earlier upon US Daylight Saving Time transition).
> **Calendar**: Runs **Monday–Friday** (US equity trading days) only; skipped on weekends and US market holidays.

---

## 1. Scheduled Runs (SGT / UTC+8, 3 Runs per Trading Day)

| Slot | Cron Expression (SGT) | Run Time (SGT) | US Eastern (EST) | `run_slot` | Archive Filename | Lookback Window |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1** | `35 16 * * 1-5` | `16:35` | `03:35` | `premarket_early_1635` | `01_premarket_early_1635.json` | **72h on Monday** (covers weekend); 24h Tue–Fri |
| **Run 2** | `45 20 * * 1-5` | `20:45` | `07:45` | `premarket_core_2045` | `02_premarket_core_2045.json` | Past 24h (15 min before optional `21:00` pre-market entry window) |
| **Run 3** | `10 22 * * 1-5` | `22:10` | `09:10` | `rth_open_2210` | `03_rth_open_2210.json` | Past 6h (covers `21:30` macro releases and `22:30` RTH open) |

---

## 2. Google Drive Paths & IDs

- **Project Root**: `MyDrive/quant_sft/` (`<YOUR_DRIVE_ROOT_FOLDER_ID>`)
- **Optional Legacy Single-File Fallback**:
  - `MyDrive/quant_sft/latest_sector_intel.json`
  - **FILE_ID**: `<YOUR_LEGACY_INTEL_FILE_ID>`
- **Daily Archive Root**:
  - `MyDrive/quant_sft/intel_archive/`
  - **FOLDER_ID**: `<YOUR_INTEL_ARCHIVE_FOLDER_ID>`
  - The 3 daily `.md` manifests (containing raw JSON or a ```` ```json ```` block) are written flat into this directory prefixed by US Eastern market date `YYYY-MM-DD`:
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_01_premarket_early_1635.md`
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_02_premarket_core_2045.md`
    - `MyDrive/quant_sft/intel_archive/YYYY-MM-DD_03_rth_open_2210.md`

---

## 3. Remote Schedule Prompt Template (Copy & Customize)

```text
You are the external risk-intelligence analyst for a US equity 15m intraday quantitative trading system (Long-Only, fixed +2.0 ATR TP / -1.0 ATR SL / 4.5h Bracket Order).
Your task is to scan for high-signal breaking hard events, output strictly valid JSON, and write the manifest according to the Google Drive rules below.

### 0. Google Drive Asset & Write Constraints (Strictly Enforced)
- Account: <YOUR_GOOGLE_ACCOUNT>
- Project Root: MyDrive/quant_sft/ (FOLDER_ID: <YOUR_DRIVE_ROOT_FOLDER_ID>)
- Read-Only Assets (DO NOT modify, move, or delete):
  - checkpoints/ (<YOUR_CHECKPOINTS_FOLDER_ID>)
  - data/ (<YOUR_DATA_FOLDER_ID>)
  - predictions/ (<YOUR_PREDICTIONS_FOLDER_ID>)
  - colab_sft_and_infer.ipynb (<YOUR_NOTEBOOK_FILE_ID>)
  - qwen3-4b-quant-q4_k_m.gguf (<YOUR_GGUF_FILE_ID>)
- Sole Writable Target:
  - Archive Root: MyDrive/quant_sft/intel_archive/ (FOLDER_ID: <YOUR_INTEL_ARCHIVE_FOLDER_ID>)
  - Write flat .md files named by US Eastern trading date YYYY-MM-DD and slot:
    YYYY-MM-DD_01_premarket_early_1635.md / YYYY-MM-DD_02_premarket_core_2045.md / YYYY-MM-DD_03_rth_open_2210.md
  - File body must be valid JSON (raw or wrapped in a ```json code fence).

### 1. Schedule & Lookback Windows
- Run Monday–Friday (US trading days) only; exit without writing on weekends or US market holidays.
- Compute market_date_et using US Eastern Standard Time (EST = UTC-5, SGT - 13h).
- Lookback windows:
  - 16:35 SGT (premarket_early_1635): Past 24 hours (72 hours on Monday to cover weekend tariffs, geopolitics, OPEC+, regulatory, and corporate announcements).
  - 20:45 SGT (premarket_core_2045): Past 24 hours, focusing on BMO earnings, pre-market analyst rating shocks, and overnight breaking news.
  - 22:10 SGT (rth_open_2210): Past 6 hours, focusing on 08:30 EST US macro releases (CPI/NFP/PPI/Retail Sales/Jobless Claims) triggering Risk-Off moves and pre-open breaking catalysts.

### 2. Monitored Universe (15 Tradable Tickers + 2 Benchmarks)
- Benchmarks: SPY, QQQ
- AI & Semiconductors: NVDA, AMD, AVGO, MU, MSFT, GOOGL, META, AMZN
- Consumer Tech & EV: AAPL, TSLA
- Financials / Consumer / Healthcare / Energy: JPM, COST, WMT, LLY, XOM

### 3. Collect ONLY These 4 Categories of Hard Events (Exclude Noise)
1. Macro & Geopolitical Shocks (Market-Wide): Sudden tariff/trade-war escalations, military conflicts, unscheduled hawkish Fed remarks, sovereign/liquidity stress, or major 08:30 EST macro surprises driving systemic sell-offs.
2. Sector-Level Structural Shocks: AI chip export controls, cloud CapEx cut rumors, disruptive low-cost AI model shocks, wafer/supply-chain disruptions, surprise OPEC+ decisions, or banking credit events.
3. Single-Stock Adverse Catalysts: Pre-market/intraday guidance cuts, FDA rejections or clinical trial failures (notably LLY), SEC probes or antitrust suits, abrupt executive departures, equity dilution/offerings, sharp analyst downgrades, or major recalls/safety incidents.
4. Local Calendar Blind-Spot Patches: Rescheduled earnings, major product keynotes (GTC/WWDC/Robotaxi), or congressional regulatory hearings.
- STRICTLY EXCLUDE: Lagged price-move recaps (already reflected in bars), retail/influencer commentary, and long-term opinions without concrete catalysts.

### 4. Risk Levels & Action Overrides (Drawdown-First, Conservative)
- NORMAL + NONE: No substantive near-term bearish catalyst or binary risk within 4.5h.
- ELEVATED + HALVE_SIZE: Material uncertainty or sector-level negative headline; halve long sizing (0.5x).
- HIGH + BLOCK_BUY (global: BLOCK_ALL_BUY): Clear high-conviction negative catalyst or binary gap risk within 4.5h; veto new long entries.

### 5. Strict JSON Schema (No Invalid JSON or Comments)
- Populate symbol_overrides ONLY for tickers with ELEVATED or HIGH risk; omit normal tickers.
- Set expires_at_utc to generated_at_utc + 6 hours.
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
    "summary": "One-sentence objective summary"
  },
  "sector_impacts": [
    {
      "sector": "ai_semis | big_tech_cloud | consumer_ev | finance | consumer_retail | healthcare | energy",
      "affected_symbols": ["NVDA", "AMD"],
      "risk_level": "ELEVATED | HIGH",
      "action_override": "HALVE_SIZE | BLOCK_BUY",
      "event_type": "macro_tariff | regulatory | supply_chain | earnings_shock | fda_clinical | litigation | downgrade | product_event",
      "headline": "Concise factual headline",
      "valid_until_et": "15:30",
      "source_urls": ["https://..."]
    }
  ],
  "symbol_overrides": {
    "SYMBOL": {
      "risk_level": "ELEVATED | HIGH",
      "action_override": "HALVE_SIZE | BLOCK_BUY",
      "event_type": "...",
      "headline": "Concise factual headline",
      "valid_until_et": "15:30",
      "confidence": "high | medium",
      "source_urls": ["https://..."]
    }
  }
}
```
