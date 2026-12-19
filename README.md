# Cairn Arch — Pre-Training Architecture & Optimizer Scaling (`50M → 150M`)

<p align="left">
  <a href="https://cairnlab.cv"><img src="https://img.shields.io/badge/Lab-Cairn%20AI-111111?style=flat-square" alt="Cairn AI"></a>
  <a href="https://huggingface.co/CairnLab"><img src="https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=flat-square" alt="Hugging Face"></a>
  <a href="REPORT.md"><img src="https://img.shields.io/badge/Report-TR--01%20Verified-059669?style=flat-square" alt="Technical Report"></a>
  <img src="https://img.shields.io/badge/Stack-Pure%20JAX%20%2F%20Optax-1D4ED8?style=flat-square" alt="JAX">
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748B?style=flat-square" alt="Apache 2.0">
</p>

**Cairn Arch** is the open pre-training research codebase of **[Cairn Artificial Intelligence](https://cairnlab.cv)** investigating how much representation density and sample efficiency can be extracted from compact foundation backbones (**Motif** / **Chord** / **Cadenza** roadmap) under strict equal-FLOPs and accessible hardware budgets (**Google Colab `TPU v5e-1`**, **Kaggle `TPU v5e-8`**).

> **Full Technical Report (website & publication ready):** [`REPORT.md`](REPORT.md) · Machine-readable metrics: [`report.json`](report.json)

---

## Verified Equal-FLOPs Scaling Results (`FineWeb-Edu`, `TPU v5e-1`)

All configurations were trained on **26.2M real `FineWeb-Edu` tokens** (`400` optimizer steps × `65,536` tokens/step, identical batch order, fixed validation split, native `bfloat16`, **0 loss spikes**).

![150M Equal-FLOPs Scaling Ladder on FineWeb-Edu](assets/scaling_150m_tpu_v5e1.png)

### Scale Point 2 — `150M` (`18` layers, `d_model = 768`)

| Run | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | Gain vs Prev | `Tok/s` (`1× v5e`) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_150m` (`AdamW 2e-3`) | 113.28M | 0 | `5.2447` | `1.8916` | — | `50,499` | `0` |
| `ablation_150m_muonh` (`+ MuonH`) | 113.28M | 0 | **`4.3314`** | **`1.5622`** | **`-0.913 nats` (`-0.329 BPB`)** | `49,188` | `0` |
| `ablation_150m_mhc_engram` (`+ 4-stream mHC + Engram 5× LR`) | 117.04M (+3.3%) | 33.55M | **`4.2272`** | **`1.5246`** | **`-0.104 nats` (`-0.038 BPB`)** | `12,750` | `0` |

### Scale Point 1 — `50M` (`8` layers, `d_model = 512`)

![50M Equal-FLOPs Ablation on FineWeb-Edu](assets/ablation_50m_round2.jpg)

| Run | Active Backbone | Engram $O(1)$ | `Val Loss` | `Val BPB` | Gain vs Prev | `Tok/s` (`1× v5e`) | Spikes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_50m` (`AdamW 3e-3`) | 23.60M | 0 | `5.5174` | `1.9900` | — | `133,868` | `0` |
| `ablation_50m_muonh` (`+ MuonH`) | 23.60M | 0 | **`4.4650`** | **`1.6104`** | **`-1.052 nats` (`-0.380 BPB`)** | `132,005` | `0` |
| `ablation_50m_mhc` (`+ 4-stream mHC`) | 24.42M (+3.5%) | 0 | **`4.3672`** | **`1.5751`** | **`-0.098 nats` (`-0.035 BPB`)** | `46,981` | `0` |
| `ablation_50m_mhc_engram` (`+ Engram 5× LR`) | 25.08M (+2.7%) | 16.78M | **`4.3506`** | **`1.5691`** | **`-0.017 nats` (`-0.006 BPB`)** | `43,822` | `0` |

### Key Takeaways

- **Cross-Scale Efficiency:** `50M MuonH + 4-stream mHC + Engram` (`25.1M` active backbone parameters, `1.5691 BPB`) beats vanilla `150M AdamW` (`113.3M` active parameters, `1.8916 BPB`) by **`-0.323 BPB` (`-0.894 nats`)** and nearly matches `150M MuonH` (`1.5622 BPB`) at **4.5× fewer active parameters**.
- **`MuonH` is nearly free in wall-clock time:** `-0.913 nats` at `150M` (`-1.052 nats` at `50M`) with only `2.6%` throughput overhead (`49.2k` vs `50.5k tok/s`).
- **Honest systems tradeoff:** Unfused XLA 4-stream `mHC + Engram` delivers the lowest validation BPB at every FLOPs checkpoint (`-0.104 nats` over `MuonH` at `150M`), but slows wall-clock throughput by `~3.9×` on 18 layers without a custom fused Pallas/Triton kernel. See [`REPORT.md`](REPORT.md#5-failed-experiments--engineering-tradeoffs) for all 5 documented failures and engineering lessons.

---

## Modular Architecture Stack (YAML-Togglable)

| Flag | Module | Implementation |
|---|---|---|
| `use_muonh: true` | **MuonH + WSD** | 5-step Newton-Schulz orthogonalization + Hyperball projection onto initial Frobenius radius `||W_0||_F` ([`optim.py`](src/track_a/optim.py)) |
| `mhc_streams: 4` | **Manifold-Constrained Hyper-Connections (mHC)** | 4 parallel residual streams with Birkhoff polytope projection via unrolled Sinkhorn-Knopp ([`mhc.py`](src/track_a/mhc.py)) |
| `use_engram: true` | **Engram Conditional Memory** | $O(1)$ multi-hash bigram/trigram lookup table (`5× LR` optimizer group) + RMSNorm contextual gate + causal depthwise Conv1D ([`engram.py`](src/track_a/engram.py)) |
| `num_loops: 2` | **Looped Transformer** | Recurrent execution of middle blocks with step conditioning ([`model.py`](src/track_a/model.py)) |
| `mtp_steps: 1` | **ECHO / Multi-Token Prediction** | Shared-weight lookahead head (optional ablation) |

---

## Reproducibility

### Local CPU / Unit Tests

```bash
git clone https://github.com/Cairn-Artificial-intelligence/cairn-arch.git
cd cairn-arch
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -v
python -m track_a.train --config configs/toy_local.yaml
```

### Cloud TPU Notebooks

| Experiment | Target Hardware | Notebook |
|---|---|---|
| `50M` Equal-FLOPs 4-Way Ablation | Google Colab `TPU v5e-1` | [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) |
| `150M` Equal-FLOPs Scaling Ladder | Google Colab `TPU v5e-1` | [`notebooks/colab_150m_scaling.ipynb`](notebooks/colab_150m_scaling.ipynb) |
| `150M` Multi-Chip Scaling | Kaggle `TPU VM v5e-8` | [`notebooks/kaggle_150m_scaling.ipynb`](notebooks/kaggle_150m_scaling.ipynb) |
| Full `50M → 150M` Matrix | Kaggle `TPU VM v5e-8` | [`notebooks/kaggle_tpu_v5e8_runner.ipynb`](notebooks/kaggle_tpu_v5e8_runner.ipynb) |

---

## Related Cairn Repositories

- **[`Cairn-Artificial-intelligence/cairn-posttrain`](https://github.com/Cairn-Artificial-intelligence/cairn-posttrain)** — Anti-cheat fuzzing harness, DuckDB token-entropy profiler, and late-2026 3-Arm RLVR (`Dr.GRPO / DAPO / SAPO / Tree-GRPO`).
- **[`huggingface.co/CairnLab`](https://huggingface.co/CairnLab)** — Model weights (**Motif / Chord / Cadenza**), evaluation datasets, and interactive Spaces.
- **[`cairnlab.cv`](https://cairnlab.cv)** — Cairn Artificial Intelligence research portal.
