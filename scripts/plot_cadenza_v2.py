"""Publication-grade 4-panel grant chart generator for CAIRN-TR-2026-06 (Cadenza v2).

Safe to import and invoke IN-PROCESS after training on TPU (`matplotlib.use("Agg")`)
so zero subprocesses ever risk touching `libtpu.so`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE_MAP: dict[str, tuple[str, str, str]] = {
    "cadenza_v2_01_baseline_150m": ("#dc2626", "--", "Flat 18L AdamW (150M)"),
    "cadenza_v2_02_flat_150m_muonh": ("#16a34a", "--", "Flat 18L MuonH (150M)"),
    "cadenza_v2_03_elr_dd": ("#2563eb", "-", "ELR 8L×K=4 + Engram + DD"),
    "cadenza_v2_04_elr_no_dd": ("#7c3aed", ":", "ELR 8L×K=4 + Engram (No DD)"),
    "cadenza_v2_05_full_mhc_elr": ("#ea580c", "-", "Full Cadenza (mHC+ELR+Engram+DD)"),
}


def _load_metrics(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_plot(runs_dir: str | Path, out_path: str | Path) -> Path:
    root = Path(runs_dir)
    runs: dict[str, list[dict[str, Any]]] = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists()):
        runs[sub.name] = _load_metrics(sub)
    if not runs:
        raise SystemExit(f"No runs with metrics.jsonl found under {root}")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=180)
    fig.suptitle(
        "Cairn Cadenza v2 (TPU v5e-8, FineWeb-Edu 104.9M tok/arm): Elastic Latent Recurrence & Depth Distillation",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    ax_bpb, ax_depth, ax_agree, ax_gnorm = axes.flat

    # Panel 1: Val BPB vs Tokens Seen
    for name, rows in runs.items():
        color, ls, label = STYLE_MAP.get(name, ("#334155", "-", name))
        vrows = [r for r in rows if "val_bpb" in r]
        if vrows:
            ax_bpb.plot(
                [r["tokens_seen"] / 1e6 for r in vrows],
                [r["val_bpb"] for r in vrows],
                color=color,
                linestyle=ls,
                linewidth=2.1,
                marker="o",
                markersize=4.5,
                label=label,
            )
    ax_bpb.set_title("1. Validation BPB vs Tokens Seen (K_max exit)", fontsize=11, fontweight="bold")
    ax_bpb.set_xlabel("Tokens Seen (Millions)")
    ax_bpb.set_ylabel("Validation Bits-per-Byte (lower = better)")
    ax_bpb.grid(True, alpha=0.28)
    ax_bpb.legend(fontsize=8)

    # Panel 2: Inference Depth Elasticity (K=1..4) + Flat 150M MuonH reference + Entropy-Routed K_avg=2.5
    flat_muon_final = None
    if "cadenza_v2_02_flat_150m_muonh" in runs:
        v = [r for r in runs["cadenza_v2_02_flat_150m_muonh"] if "val_bpb" in r]
        if v:
            flat_muon_final = v[-1]["val_bpb"]
            ax_depth.axhline(
                flat_muon_final,
                color="#16a34a",
                linestyle="--",
                linewidth=1.6,
                label=f"Flat 18L MuonH ({flat_muon_final:.3f})",
            )

    elastic_names = [n for n, rows in runs.items() if any("val_bpb_k1" in r for r in rows)]
    for name in elastic_names:
        color, ls, label = STYLE_MAP.get(name, ("#334155", "-", name))
        vrows = [r for r in runs[name] if "val_bpb_k1" in r]
        last = vrows[-1]
        ks = [k for k in range(1, 9) if f"val_bpb_k{k}" in last]
        ys = [last[f"val_bpb_k{k}"] for k in ks]
        ax_depth.plot(ks, ys, color=color, linestyle=ls, linewidth=2.2, marker="s", markersize=6, label=label)
        if "val_bpb_ent_routed_50" in last:
            k_avg = 0.5 * (ks[0] + ks[-1])
            ax_depth.scatter(
                [k_avg],
                [last["val_bpb_ent_routed_50"]],
                color=color,
                marker="*",
                s=190,
                edgecolor="black",
                linewidth=0.6,
                zorder=6,
                label=f"{label.split(' ')[0]} Ent-Routed (K≈{k_avg:.1f}: {last['val_bpb_ent_routed_50']:.3f})",
            )
    ax_depth.set_title("2. Elastic Depth Curve (K=1..4) & Entropy Routing", fontsize=11, fontweight="bold")
    ax_depth.set_xlabel("Recurrent Core Loops K (Same Weights)")
    ax_depth.set_ylabel("Final Validation BPB (lower = better)")
    ax_depth.set_xticks([1, 2, 3, 4])
    ax_depth.grid(True, alpha=0.28)
    ax_depth.legend(fontsize=7.5)

    # Panel 3: Self-Speculative loop_draft Agreement (K=1 <-> K=4) by Token Entropy
    if elastic_names:
        labels_short = []
        all_ag, low_ag, high_ag = [], [], []
        for name in elastic_names:
            last = [r for r in runs[name] if "val_draft_agree_k1_kmax" in r][-1]
            labels_short.append(STYLE_MAP.get(name, ("", "", name))[2].replace(" + Engram", ""))
            all_ag.append(100.0 * last["val_draft_agree_k1_kmax"])
            low_ag.append(100.0 * last.get("val_agree_low_ent_k1_kmax", 0.0))
            high_ag.append(100.0 * last.get("val_agree_high_ent_k1_kmax", 0.0))
        x = np.arange(len(labels_short))
        w = 0.25
        ax_agree.bar(x - w, low_ag, w, label="Low-Entropy 50% (Easy)", color="#10b981")
        ax_agree.bar(x, all_ag, w, label="All Tokens", color="#3b82f6")
        ax_agree.bar(x + w, high_ag, w, label="High-Entropy 50% (Forks)", color="#ef4444")
        for idx in range(len(labels_short)):
            ax_agree.text(x[idx] - w, low_ag[idx] + 1.0, f"{low_ag[idx]:.1f}%", ha="center", fontsize=7.5)
            ax_agree.text(x[idx], all_ag[idx] + 1.0, f"{all_ag[idx]:.1f}%", ha="center", fontsize=7.5)
            ax_agree.text(x[idx] + w, high_ag[idx] + 1.0, f"{high_ag[idx]:.1f}%", ha="center", fontsize=7.5)
        ax_agree.set_xticks(x)
        ax_agree.set_xticklabels(labels_short, fontsize=8)
        ax_agree.set_ylim(0, 105)
        ax_agree.legend(fontsize=8)
    ax_agree.set_title("3. Self-Speculative Draft Agreement (K=1 ↔ K=4)", fontsize=11, fontweight="bold")
    ax_agree.set_ylabel("Top-1 Token Agreement (%)")
    ax_agree.grid(True, axis="y", alpha=0.28)

    # Panel 4: Gradient Norm Stability
    for name, rows in runs.items():
        color, ls, label = STYLE_MAP.get(name, ("#334155", "-", name))
        ax_gnorm.plot(
            [r["step"] for r in rows],
            [r["grad_norm"] for r in rows],
            color=color,
            linestyle=ls,
            linewidth=1.3,
            alpha=0.88,
            label=label,
        )
    ax_gnorm.set_title("4. Training Stability (Global Gradient Norm)", fontsize=11, fontweight="bold")
    ax_gnorm.set_xlabel("Optimizer Step")
    ax_gnorm.set_ylabel("Global Grad Norm")
    ax_gnorm.grid(True, alpha=0.28)
    ax_gnorm.legend(fontsize=7.5)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close(fig)
    print(f"[plot] Saved Cadenza v2 grant chart -> {out}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Render 4-panel Cadenza v2 grant chart.")
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    render_plot(args.runs_dir, args.out)


if __name__ == "__main__":
    main()
