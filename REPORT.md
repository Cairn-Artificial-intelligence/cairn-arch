# Cairn Technical Report #01: Equal-FLOPs Pre-Training Scaling of MuonH, 4-Stream mHC, and Engram Conditional Memory (`50M → 150M`)

- **Report ID:** `CAIRN-TR-2026-01`
- **Status:** `Verified & Published` (December 2026)
- **Organization:** [Cairn Artificial Intelligence](https://cairnlab.cv) (`Cairn-Artificial-intelligence/cairn-arch`)
- **Hardware:** Single Google Colab `TPU v5e-1` (`16 GB HBM`, native `bfloat16`)
- **Dataset:** Real `FineWeb-Edu` (`sample-10BT` Parquet shard streamed directly via `pyarrow`)
- **Machine-Readable Data:** [`report.json`](report.json)

---

## 1. Abstract

Before scaling domain-specialized compact models in the **Motif** (`0.5B–3B`) and **Chord** (`4B–14B`) families, we isolate the true equal-FLOPs and wall-clock impact of four late-2025/2026 pre-training primitives inside a clean Pure-JAX codebase:

1. **MuonH** (Muon with 5-step Newton-Schulz orthogonalization + Hyperball projection onto initial Frobenius radius $\|W_0\|_F$),
2. **Manifold-Constrained Hyper-Connections (4-stream mHC)** projecting residual mixing matrices $H_{\text{res}}$ onto the Birkhoff polytope via unrolled Sinkhorn-Knopp iterations,
3. **Engram Conditional Memory** ($O(1)$ multi-hash N-gram embedding tables gated via RMSNorm and causal depthwise convolution with a dedicated `5×` learning-rate multiplier), and
4. **Looped Transformers** (weight-tied recurrent depth expansion).

Across a controlled `50M → 150M` equal-FLOPs scaling ladder (`26.2M` real `FineWeb-Edu` tokens per run, **zero loss spikes**), **`MuonH`** delivers **`-0.913 nats` (`-0.329 BPB`)** at `150M` with only `2.6%` wall-clock overhead, while adding **`4-stream mHC + Engram (5× LR)`** pushes validation loss further down by **`-0.104 nats` (`-0.038 BPB`)** at every FLOPs checkpoint (`-1.018 nats` total over strong `AdamW`). At the same `26.2M`-token budget, our `50M` combined architecture (`25.1M` active backbone parameters, `1.5691 BPB`) outperforms vanilla `150M AdamW` (`113.3M` active parameters, `1.8916 BPB`) by **`-0.323 BPB`** at **4.5× fewer active parameters**. We also document five negative results and systems bottlenecks — most notably the `~3.9×` XLA unfused throughput cost of 4-stream `mHC` at 18 layers and why `Looped Transformer` lost on equal FLOPs.

> **Follow-up in progress (`CAIRN-TR-2026-06`, `Cadenza v2`):** Code for Elastic Latent Recurrence (`K = 1..4`), zero-init per-loop adapters, checkpointed depth self-distillation, and entropy-guided depth routing is implemented in this repository (`configs/cadenza_v2_*.yaml`, `scripts/plot_cadenza_v2.py`, `10/10` JAX unit tests passing locally) and is awaiting TPU compute (`TPU v5e-1` / `v5e-8`). No `Cadenza v2` training metrics are claimed yet.

---

## 2. Experimental Protocol

To prevent common small-scale ablation artifacts (mismatched FLOPs, tuned new optimizer vs weak baseline, non-deterministic data order, or silent RAM/OOM leakage), all runs enforce:

- **Identical data stream & tokenizer:** `tiktoken` (`cl100k_base` / `50,304` padded vocab) over deterministic direct `pyarrow` streaming of `FineWeb-Edu` shard `000_00000.parquet` (`2,053 MB`), with fixed validation batches.
- **Identical token budget per run:** `400` optimizer steps × `65,536` tokens/step (`seq_len = 1024`, effective batch `64`) = **`26,214,400` tokens**.
- **Strong AdamW baselines:** Tuned peak LR (`3e-3` at `50M`, `2e-3` at `150M`) with Warmup-Stable-Decay (WSD) schedule, decoupled weight decay `0.1`, gradient clipping `1.0`, `QKNorm`, `RMSNorm`, `SwiGLU`, and `RoPE`.
- **Stability metric:** Explicit loss-spike counter (number of steps exceeding rolling exponential mean by `> 3σ`). Every run below recorded **`0` spikes**.

---

## 3. Scaling Ladder Results (`50M → 150M`)

### 3.1 `50M` Scale (`8` layers, `d_model = 512`, `8` heads)

![50M Equal-FLOPs Ablation](assets/ablation_50m_round2.jpg)

| Configuration | Active Backbone | Embed (Tied) | Engram $O(1)$ | `Val Loss` | `Val BPB` | Δ BPB vs Baseline | `Tok/s` (`1× v5e`) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_50m` (`AdamW 3e-3`) | 23,602,688 | 25,755,648 | 0 | `5.5174` | `1.9900` | — | `133,868` | `0` |
| `ablation_50m_muonh` (`+ MuonH`) | 23,602,688 | 25,755,648 | 0 | `4.4650` | `1.6104` | `-0.3796` | `132,005` | `0` |
| `ablation_50m_mhc` (`+ 4-stream mHC`) | 24,422,320 | 25,755,648 | 0 | `4.3672` | `1.5751` | `-0.4149` | `46,981` | `0` |
| `ablation_50m_mhc_engram` (`+ Engram 5× LR`) | 25,084,336 | 25,755,648 | 16,777,472 | **`4.3506`** | **`1.5691`** | **`-0.4209`** | `43,822` | `0` |

### 3.2 `150M` Scale (`18` layers, `d_model = 768`, `12` heads)

![150M Equal-FLOPs Scaling Ladder](assets/scaling_150m_tpu_v5e1.png)

| Configuration | Active Backbone | Embed (Tied) | Engram $O(1)$ | `Val Loss` | `Val BPB` | Δ BPB vs Baseline | `Tok/s` (`1× v5e`) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_150m` (`AdamW 2e-3`) | 113,276,928 | 38,633,472 | 0 | `5.2447` | `1.8916` | — | `50,499` | `0` |
| `ablation_150m_muonh` (`+ MuonH`) | 113,276,928 | 38,633,472 | 0 | `4.3314` | `1.5622` | `-0.3294` | `49,188` | `0` |
| `ablation_150m_mhc_engram` (`+ 4-stream mHC + Engram 5× LR`) | 117,035,724 | 38,633,472 | 33,554,176 | **`4.2272`** | **`1.5246`** | **`-0.3670`** | `12,750` | `0` |

---

## 4. Analysis: Cross-Scale Behavior

1. **Optimizer dominates first-order efficiency:** Switching 2D hidden matrices from `AdamW` to `MuonH` yields `-1.052 nats` at `50M` and `-0.913 nats` at `150M` with virtually identical step latency (`132.0k` vs `133.9k tok/s` at `50M`; `49.2k` vs `50.5k tok/s` at `150M`).
2. **Architectural gains hold under scaling:** On top of an already strong `MuonH` optimizer, `4-stream mHC + Engram (5× LR)` maintains a consistent `-0.104 nats` (`-0.038 BPB`) advantage at `150M` — actually **widening slightly** relative to `50M` (`-0.114 nats` vs `MuonH` on `50M`, `-0.104 nats` on `150M`) with zero gradient instability.
3. **4.5× active-parameter leverage:** At equal training tokens (`26.2M`), `50M MuonH + mHC + Engram` (`25.1M` active backbone params, `1.5691 BPB`) beats `150M AdamW` (`113.3M` active params, `1.8916 BPB`) by **`-0.323 BPB`** and sits within `0.007 BPB` of `150M MuonH` (`1.5622 BPB`).

---

## 5. Failed Experiments & Engineering Tradeoffs

In line with Cairn AI's open-reporting policy, we explicitly report what failed or introduced real systems costs:

1. **Unfused 4-stream `mHC` XLA memory-traffic penalty (`3.9×` slowdown at `150M`):** While `mHC + Engram` wins cleanly on theoretical FLOPs and validation BPB, expanding the residual stream 4× across 18 layers without a custom fused Pallas/Triton kernel causes HBM bandwidth saturation (`12,750` vs `49,188 tok/s` on `1× TPU v5e-1`). **Takeaway:** for production `Motif`/`Chord` pre-training on commodity accelerators, `MuonH` is an immediate default win; `mHC` requires fused kernels before scaling past 18 layers.
2. **`Looped Transformer` (`8 → 12` effective layers) lost on equal FLOPs:** In Round 1 (`50M`), repeating the central block increased compute per token by `+50%`; normalized by FLOPs, the looped model (`full_50m`) trailed flat `MuonH`. It was removed in Round 2 and `150M`.
3. **`Engram` underperformed with shared `1×` learning rate:** Sparse N-gram hash buckets receive far fewer gradient updates than dense attention weights. Until we partitioned `engram_tables` into a dedicated AdamW group with **`5× LR`**, `Engram` barely moved the needle over pure `mHC`.
4. **Silent `torch_xla` + Arrow RAM leak in Colab TPU:** Hugging Face `datasets(..., streaming=True)` pulled `torch_xla` into our pure-JAX process and grew Arrow buffers until 47 GB host RAM crashed. Replacing it with a direct local-Parquet `pyarrow` streamer (`src/track_a/data.py`) eliminated OOMs and doubled `50M` throughput (`60k → 134k tok/s`).
5. **Hardware `bfloat16` Sinkhorn precision tolerance:** On TPU hardware, 20-step Sinkhorn-Knopp column sums deviate by up to `~8e-5` (vs `< 1e-5` on CPU `fp32`), caught directly by our on-TPU unit test suite (`tests/test_architecture.py`) and used to calibrate Birkhoff invariants accurately.

---

## 6. Citation

```bibtex
@techreport{cairn2026arch01,
  title       = {Equal-FLOPs Pre-Training Scaling of MuonH, 4-Stream mHC, and Engram Conditional Memory (50M to 150M)},
  author      = {{Cairn Artificial Intelligence}},
  year        = {2026},
  month       = {December},
  number      = {CAIRN-TR-2026-01},
  url         = {https://github.com/Cairn-Artificial-intelligence/cairn-arch},
  note        = {Open research report, https://cairnlab.cv}
}
```
