---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags:
  - finance
  - quantitative-trading
  - us-equities
  - lora
  - gguf
  - qwen3
  - structured-output
language:
  - en
  - zh
pipeline_tag: text-generation
---

# Quant Toy — `Qwen3-4B-Instruct-2507` (LoRA + Q4_K_M GGUF)

Fine-tuned `Qwen/Qwen3-4B-Instruct-2507` model for **US Equity 15m Long-Only Intraday Setup Grading & Dynamic Position Sizing**, part of the open-source **[finnianryan/quant-toy](https://github.com/finnianryan/quant-toy)** project.

> **Disclaimer**: For quantitative research and educational paper-trading experiments only. Not financial advice.

## Model Role in the System

Rather than replacing a statistical model outright, this fine-tuned 4B LLM works as a **dynamic position-sizing & microstructure filter** on top of a calibrated Tabular Tree model (`70% LightGBM + 30% Logistic + Isotonic`):

- **Tree Calibrator** selects Grade A entry candidates on 15 liquid US large-cap equities (`15m` bars, `+2.0 ATR TP / -1.0 ATR SL / 18-bar 4.5h timeout`, no overnight holds).
- **This LLM** reads a structured technical snapshot (multi-timeframe trend, dual-benchmark SPY/QQQ CAPM alpha, VWAP/PMH/PDH anchors, ToD RVOL, trailing 10-bar candle microstructure, macro & event risk) and outputs strict causal JSON:

```json
{
  "analysis": "1d:bullish/1h:bullish; QQQ alpha +0.42%; holding above VWAP (+0.18%); strong 1.6x ToD RVOL; vol_regime normal, event_risk low — high-conviction Grade A 2:1 long setup.",
  "setup_grade": "A",
  "action": "BUY"
}
```

- **Dynamic Sizing Rule**: `Tree(A) + LLM(BUY) -> 5.0%` equity; `Tree(A) + LLM(SKIP) -> 3.0%` equity.

## Included Files

- `qwen3-4b-quant-q4_k_m.gguf` (`~2.4 GB`): Merged & quantized `Q4_K_M` GGUF ready for CPU inference via `llama.cpp` (`llama-server`).
- `best_lora/`: Original PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, tokenizer files) for `Qwen/Qwen3-4B-Instruct-2507`.

## Training Summary

- **Dataset**: 17,882 train / 2,400 val / 2,400 test SFT samples (~25% BUY / ~75% stratified SKIP), chronologically split with a 3-day embargo. Available in [finnianryan/quant-toy](https://github.com/finnianryan/quant-toy/tree/main/datasets/sft).
- **LoRA Config**: `r=16`, `alpha=32`, `dropout=0.05`, all Attention + MLP projections (`33,030,144` trainable params, `0.8145%`).
- **Loss**: Completion-Only Loss (loss computed strictly on the assistant JSON response).
- **Convergence**: 1 Epoch (559 steps, effective batch size 32, cosine LR `2e-4`, `bf16 + SDPA`), final Train Loss `0.0172` / Val Loss `0.0131`.

## Out-of-Sample Evaluation

- **Test Set (`n=2,400`)**: `100.00%` JSON valid, `100.00%` exact key order (`analysis -> setup_grade -> action`), `74.79%` Action Acc, `66.71%` Grade Acc.
- **Continuous Out-of-Sample Backtest (first 15,000 test bars, 5 bps round-trip slippage)**:
  - `Tree Baseline (A)`: 649 trades, `+1.61%` return, `-0.20%` Max DD, `+5.393` Sharpe, `1.142` PF.
  - **`Tree(A) + Qwen3-4B Dynamic Sizing (5%/3%)`**: 649 trades, `+1.40%` return, **`-0.13%` Max DD (-35% drawdown)**, **`+6.202` Sharpe**, **`1.150` PF**.
  - **`Tree(A) & LLM(A)` Consensus**: 92 trades, **`33.70%` TP rate**, **`1.187` PF**.

## Quick Start (`llama.cpp`)

```bash
llama-server -hf finnianryan/quant-toy-qwen3-4b:Q4_K_M --host 127.0.0.1 --port 8080 --ctx-size 2048
```
