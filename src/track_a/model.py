"""Unified modular JAX Transformer supporting Vanilla, mHC, Engram, Looped, and ECHO-MTP."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .config import ModelConfig
from .engram import compute_ngram_hash_indices, engram_forward, init_engram_params
from .layers import (
    attention_forward,
    init_attention_params,
    init_swiglu_params,
    precompute_rope,
    rms_norm,
    swiglu_forward,
)
from .mhc import init_mhc_params, mhc_apply_sublayer


def _init_block_params(key: jax.Array, cfg: ModelConfig, resid_scale: float) -> dict[str, Any]:
    k_attn, k_mlp, k_mhc1, k_mhc2 = jax.random.split(key, 4)
    block: dict[str, Any] = {
        "attn": init_attention_params(k_attn, cfg, resid_scale=resid_scale),
        "mlp": init_swiglu_params(k_mlp, cfg, resid_scale=resid_scale),
    }
    if cfg.mhc_streams > 1:
        block["mhc_attn"] = init_mhc_params(k_mhc1, cfg.d_model, cfg.mhc_streams)
        block["mhc_mlp"] = init_mhc_params(k_mhc2, cfg.d_model, cfg.mhc_streams)
    return block


def _block_forward(
    block_params: dict[str, Any],
    x_streams: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
) -> jax.Array:
    """Run one Transformer block over x_streams of shape (B, T, S, D)."""
    if cfg.mhc_streams == 1:
        x = x_streams[:, :, 0, :]
        x = x + attention_forward(block_params["attn"], x, cos, sin, cfg)
        x = x + swiglu_forward(block_params["mlp"], x, cfg)
        return x[:, :, None, :]

    x_streams = mhc_apply_sublayer(
        block_params["mhc_attn"],
        x_streams,
        lambda u: attention_forward(block_params["attn"], u, cos, sin, cfg),
        num_streams=cfg.mhc_streams,
        sinkhorn_iters=cfg.mhc_sinkhorn_iters,
    )
    x_streams = mhc_apply_sublayer(
        block_params["mhc_mlp"],
        x_streams,
        lambda u: swiglu_forward(block_params["mlp"], u, cfg),
        num_streams=cfg.mhc_streams,
        sinkhorn_iters=cfg.mhc_sinkhorn_iters,
    )
    return x_streams


def init_model_params(key: jax.Array, cfg: ModelConfig) -> dict[str, Any]:
    """Initialize full model PyTree according to ModelConfig."""
    resid_scale = (2.0 * max(cfg.effective_depth, 1)) ** -0.5

    k_emb, k_pre, k_core, k_coda, k_eng, k_loop, k_head, k_mtp = jax.random.split(key, 8)
    params: dict[str, Any] = {
        "embed": {
            "wte": jax.random.normal(k_emb, (cfg.vocab_size, cfg.d_model), dtype=jnp.float32) * 0.02,
        },
        "prelude": {},
        "core": {},
        "coda": {},
        "final_norm": jnp.ones((cfg.d_model,), dtype=jnp.float32),
    }

    pre_keys = jax.random.split(k_pre, max(cfg.prelude_layers, 1))
    for i in range(cfg.prelude_layers):
        params["prelude"][f"layer_{i}"] = _init_block_params(pre_keys[i], cfg, resid_scale)

    core_keys = jax.random.split(k_core, max(cfg.core_layers, 1))
    for i in range(cfg.core_layers):
        params["core"][f"layer_{i}"] = _init_block_params(core_keys[i], cfg, resid_scale)

    coda_keys = jax.random.split(k_coda, max(cfg.coda_layers, 1))
    for i in range(cfg.coda_layers):
        params["coda"][f"layer_{i}"] = _init_block_params(coda_keys[i], cfg, resid_scale)

    if cfg.use_engram:
        eng_keys = jax.random.split(k_eng, max(len(cfg.engram_layers), 1))
        params["engram"] = {}
        for idx, layer_id in enumerate(cfg.engram_layers):
            params["engram"][f"layer_{layer_id}"] = init_engram_params(eng_keys[idx], cfg)

    if cfg.num_loops > 1:
        # Per-loop step embedding + prelude anchor injection gate (prevents drift across loops)
        k_loop_emb, k_la = jax.random.split(k_loop)
        loop_dict: dict[str, Any] = {
            "step_emb": jax.random.normal(k_loop_emb, (cfg.num_loops, cfg.d_model), dtype=jnp.float32) * 0.02,
            "anchor_gate": jnp.full((cfg.num_loops,), -2.0, dtype=jnp.float32),  # sigmoid(-2) ~ 0.12
        }
        if cfg.loop_adapter_rank > 0:
            # 3D zero-init low-rank per-loop adapters (routed to adamw_decay, exact identity at step 0)
            loop_dict["adapter_a"] = jax.random.normal(
                k_la, (cfg.num_loops, cfg.d_model, cfg.loop_adapter_rank), dtype=jnp.float32
            ) * (cfg.d_model ** -0.5)
            loop_dict["adapter_b"] = jnp.zeros(
                (cfg.num_loops, cfg.loop_adapter_rank, cfg.d_model), dtype=jnp.float32
            )
        params["loop"] = loop_dict

    if not cfg.tie_embeddings:
        params["lm_head"] = jax.random.normal(
            k_head, (cfg.d_model, cfg.vocab_size), dtype=jnp.float32
        ) * (cfg.d_model ** -0.5)

    if cfg.mtp_steps > 0:
        # ECHO-style lightweight MTP projection reusing the last coda block (or last core block)
        params["mtp"] = {
            "norm_h": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "norm_e": jnp.ones((cfg.d_model,), dtype=jnp.float32),
            "proj": jax.random.normal(k_mtp, (2 * cfg.d_model, cfg.d_model), dtype=jnp.float32)
            * ((2 * cfg.d_model) ** -0.5),
        }

    return params


def _lm_head_logits(params: dict[str, Any], h: jax.Array, cfg: ModelConfig) -> jax.Array:
    h_norm = rms_norm(h, params["final_norm"]).astype(cfg.compute_dtype)
    if cfg.tie_embeddings:
        w = params["embed"]["wte"].astype(cfg.compute_dtype)
        return jnp.matmul(h_norm, w.T).astype(jnp.float32)
    return jnp.matmul(h_norm, params["lm_head"].astype(cfg.compute_dtype)).astype(jnp.float32)


def _coda_and_logits(
    params: dict[str, Any],
    x_streams: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cfg: ModelConfig,
    block_fn,
) -> tuple[jax.Array, jax.Array]:
    """Run coda layers, collapse residual streams, and project to float32 vocab logits."""
    for i in range(cfg.coda_layers):
        x_streams = block_fn(params["coda"][f"layer_{i}"], x_streams, cos, sin, cfg)
    h_final = jnp.mean(x_streams, axis=2)
    return _lm_head_logits(params, h_final, cfg), h_final


def _run_prelude_and_core(
    params: dict[str, Any],
    token_ids: jax.Array,
    cfg: ModelConfig,
    num_loops_override: int | None = None,
    collect_all_depths: bool = False,
):
    """Run embedding, optional Engram, prelude, and 1..K recurrent core loops."""
    b, t = token_ids.shape
    dtype = cfg.compute_dtype
    cos, sin = precompute_rope(t, cfg.head_dim, theta=cfg.rope_theta)

    emb = params["embed"]["wte"].astype(dtype)[token_ids]
    x_streams = jnp.broadcast_to(emb[:, :, None, :], (b, t, cfg.mhc_streams, cfg.d_model))

    hash_indices = None
    if cfg.use_engram:
        hash_indices = compute_ngram_hash_indices(
            token_ids,
            ngram_orders=cfg.engram_ngram_orders,
            num_heads=cfg.engram_num_heads,
            table_size=cfg.engram_table_size,
        )

    block_fn = jax.checkpoint(_block_forward, static_argnums=(4,)) if cfg.remat else _block_forward

    # 1. Prelude layers (with optional Engram memory injection at specified early layers)
    for i in range(cfg.prelude_layers):
        x_streams = block_fn(params["prelude"][f"layer_{i}"], x_streams, cos, sin, cfg)
        if cfg.use_engram and i in cfg.engram_layers:
            x_streams = engram_forward(params["engram"][f"layer_{i}"], x_streams, hash_indices, cfg)

    # 2. Core layers (repeated n_loops times for Looped / Elastic Latent Recurrence Transformer)
    n_loops = cfg.num_loops if num_loops_override is None else int(num_loops_override)
    if n_loops < 1 or n_loops > cfg.num_loops:
        raise ValueError(f"num_loops_override ({n_loops}) must be in [1, {cfg.num_loops}]")

    prelude_anchor = x_streams
    depth_states: list[jax.Array] = []
    for loop_idx in range(n_loops):
        if cfg.num_loops > 1:
            step_vec = params["loop"]["step_emb"][loop_idx].astype(dtype)[None, None, None, :]
            if loop_idx > 0:
                g = jax.nn.sigmoid(params["loop"]["anchor_gate"][loop_idx]).astype(dtype)
                x_streams = (1.0 - g) * x_streams + g * prelude_anchor + step_vec
            else:
                x_streams = x_streams + step_vec
            if cfg.loop_adapter_rank > 0:
                a = params["loop"]["adapter_a"][loop_idx].astype(dtype)
                b_mat = params["loop"]["adapter_b"][loop_idx].astype(dtype)
                x_streams = x_streams + jnp.matmul(jnp.matmul(x_streams, a), b_mat)
        for i in range(cfg.core_layers):
            x_streams = block_fn(params["core"][f"layer_{i}"], x_streams, cos, sin, cfg)
        if collect_all_depths:
            depth_states.append(x_streams)

    return x_streams, depth_states, cos, sin, block_fn


def forward_model(
    params: dict[str, Any],
    token_ids: jax.Array,
    cfg: ModelConfig,
    return_hidden: bool = False,
    num_loops_override: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Forward pass returning next-token logits (B, T, V) in float32."""
    x_streams, _, cos, sin, block_fn = _run_prelude_and_core(
        params,
        token_ids,
        cfg,
        num_loops_override=num_loops_override,
        collect_all_depths=False,
    )
    logits, h_final = _coda_and_logits(params, x_streams, cos, sin, cfg, block_fn)
    if return_hidden:
        return logits, h_final
    return logits


def compute_elastic_eval_metrics(
    params: dict[str, Any],
    input_ids: jax.Array,
    target_ids: jax.Array,
    cfg: ModelConfig,
    bytes_per_token: float = 4.0,
) -> dict[str, jax.Array]:
    """Single-pass multi-depth evaluation for Elastic Latent Recurrence (K=1..K_max).

    Measures per-depth NLL/BPB, K=1->K_max self-speculative top-1 agreement (`loop_draft`),
    and entropy-guided dynamic depth routing (bottom 50% confident tokens -> K=1, top 50% -> K_max).
    """
    _, depth_states, cos, sin, block_fn = _run_prelude_and_core(
        params, input_ids, cfg, collect_all_depths=True
    )
    k_max = len(depth_states)
    inv_bpb = 1.0 / (jnp.log(2.0) * bytes_per_token)

    metrics: dict[str, jax.Array] = {}
    nll_list: list[jax.Array] = []
    pred_list: list[jax.Array] = []
    ent_1 = jnp.zeros_like(target_ids, dtype=jnp.float32)

    for idx, x_k in enumerate(depth_states):
        logits_k, _ = _coda_and_logits(params, x_k, cos, sin, cfg, block_fn)
        log_p_k = jax.nn.log_softmax(logits_k, axis=-1)
        nll_k = -jnp.take_along_axis(log_p_k, target_ids[..., None], axis=-1)[..., 0]
        mean_nll_k = jnp.mean(nll_k)
        depth_num = idx + 1
        metrics[f"loss_k{depth_num}"] = mean_nll_k
        metrics[f"bpb_k{depth_num}"] = mean_nll_k * inv_bpb
        nll_list.append(nll_k)
        pred_list.append(jnp.argmax(logits_k, axis=-1))
        if idx == 0:
            probs_1 = jnp.exp(log_p_k)
            ent_1 = -jnp.sum(probs_1 * log_p_k, axis=-1)

    metrics["loss"] = metrics[f"loss_k{k_max}"]
    metrics["bpb"] = metrics[f"bpb_k{k_max}"]

    pred_kmax = pred_list[-1]
    agree_1 = (pred_list[0] == pred_kmax).astype(jnp.float32)
    metrics["draft_agree_k1_kmax"] = jnp.mean(agree_1)
    if k_max >= 2:
        metrics["draft_agree_k2_kmax"] = jnp.mean((pred_list[1] == pred_kmax).astype(jnp.float32))

    med = jnp.median(ent_1)
    high_mask = (ent_1 > med).astype(jnp.float32)
    low_mask = 1.0 - high_mask
    metrics["agree_low_ent_k1_kmax"] = jnp.sum(agree_1 * low_mask) / jnp.maximum(jnp.sum(low_mask), 1.0)
    metrics["agree_high_ent_k1_kmax"] = jnp.sum(agree_1 * high_mask) / jnp.maximum(jnp.sum(high_mask), 1.0)
    routed_nll = jnp.where(ent_1 > med, nll_list[-1], nll_list[0])
    metrics["bpb_ent_routed_50"] = jnp.mean(routed_nll) * inv_bpb
    return metrics


def compute_loss_and_metrics(
    params: dict[str, Any],
    input_ids: jax.Array,
    target_ids: jax.Array,
    cfg: ModelConfig,
    bytes_per_token: float = 4.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute next-token cross-entropy loss (+ optional Elastic Depth-Distill or ECHO/MTP) and BPB."""
    if cfg.elastic_loops and cfg.num_loops > 1:
        _, depth_states, cos, sin, block_fn = _run_prelude_and_core(
            params, input_ids, cfg, collect_all_depths=True
        )
        inv_bpb = 1.0 / (jnp.log(2.0) * bytes_per_token)
        logits_kmax, _ = _coda_and_logits(params, depth_states[-1], cos, sin, cfg, block_fn)
        log_p_kmax = jax.nn.log_softmax(logits_kmax, axis=-1)
        ce_kmax = jnp.mean(-jnp.take_along_axis(log_p_kmax, target_ids[..., None], axis=-1)[..., 0])

        zero = jnp.array(0.0, dtype=jnp.float32)
        if cfg.depth_distill_weight > 0.0 or cfg.elastic_aux_ce_weight > 0.0:
            tp_bf16 = jax.lax.stop_gradient(jnp.exp(log_p_kmax).astype(jnp.bfloat16))
            tlp_bf16 = jax.lax.stop_gradient(log_p_kmax.astype(jnp.bfloat16))

            def _exit_ce_and_kl(p, x_k, tgt, tp, tlp):
                lk, _ = _coda_and_logits(p, x_k, cos, sin, cfg, block_fn)
                lpk = jax.nn.log_softmax(lk, axis=-1)
                ce_k = jnp.mean(-jnp.take_along_axis(lpk, tgt[..., None], axis=-1)[..., 0])
                tp_f32 = tp.astype(jnp.float32)
                tlp_f32 = tlp.astype(jnp.float32)
                kl_k = jnp.mean(jnp.sum(tp_f32 * (tlp_f32 - lpk), axis=-1))
                return ce_k, jnp.maximum(kl_k, 0.0)

            exit_fn = jax.checkpoint(_exit_ce_and_kl) if cfg.remat else _exit_ce_and_kl
            ce_sum = zero
            kl_sum = zero
            n_mid = len(depth_states) - 1
            for x_k in depth_states[:-1]:
                ce_k, kl_k = exit_fn(params, x_k, target_ids, tp_bf16, tlp_bf16)
                ce_sum = ce_sum + ce_k
                kl_sum = kl_sum + kl_k
            aux_ce = ce_sum / max(n_mid, 1)
            depth_kl = kl_sum / max(n_mid, 1)
            ce_combined = (ce_kmax + cfg.elastic_aux_ce_weight * aux_ce) / (1.0 + cfg.elastic_aux_ce_weight)
            total_loss = ce_combined + cfg.depth_distill_weight * depth_kl
        else:
            aux_ce = zero
            depth_kl = zero
            total_loss = ce_kmax

        metrics = {
            "loss": ce_kmax,
            "bpb": ce_kmax * inv_bpb,
            "aux_ce_loss": aux_ce,
            "depth_kl": depth_kl,
            "total_loss": total_loss,
        }
        return total_loss, metrics

    logits, h_final = forward_model(params, input_ids, cfg, return_hidden=True)

    # Standard next-token loss (computed in float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, target_ids[..., None], axis=-1)[..., 0]
    ntp_loss = jnp.mean(nll)
    total_loss = ntp_loss

    metrics: dict[str, jax.Array] = {
        "loss": ntp_loss,
        "bpb": ntp_loss / (jnp.log(2.0) * bytes_per_token),
    }

    # Optional ECHO-style Multi-Token Prediction (predicts target_ids[:, 1:] from h_final[:, :-1] + embed(target[:, :-1]))
    if cfg.mtp_steps > 0 and input_ids.shape[1] > 1:
        dtype = cfg.compute_dtype
        b, t = input_ids.shape
        h_prev = h_final[:, :-1, :]  # (B, T-1, D)
        next_tok_emb = params["embed"]["wte"].astype(dtype)[target_ids[:, :-1]]  # (B, T-1, D)

        fused = jnp.concatenate(
            [
                rms_norm(h_prev, params["mtp"]["norm_h"]).astype(dtype),
                rms_norm(next_tok_emb, params["mtp"]["norm_e"]).astype(dtype),
            ],
            axis=-1,
        )
        mtp_h = jnp.matmul(fused, params["mtp"]["proj"].astype(dtype))  # (B, T-1, D)

        # ECHO weight reuse: pass through the last coda (or core) block in single-stream or expanded stream
        cos, sin = precompute_rope(t - 1, cfg.head_dim, theta=cfg.rope_theta)
        reuse_block = (
            params["coda"][f"layer_{cfg.coda_layers - 1}"]
            if cfg.coda_layers > 0
            else params["core"][f"layer_{cfg.core_layers - 1}"]
        )
        mtp_streams = jnp.broadcast_to(mtp_h[:, :, None, :], (b, t - 1, cfg.mhc_streams, cfg.d_model))
        mtp_streams = _block_forward(reuse_block, mtp_streams, cos, sin, cfg)
        mtp_out = jnp.mean(mtp_streams, axis=2)

        mtp_logits = _lm_head_logits(params, mtp_out, cfg)
        mtp_log_probs = jax.nn.log_softmax(mtp_logits, axis=-1)
        mtp_targets = target_ids[:, 1:]
        mtp_nll = -jnp.take_along_axis(mtp_log_probs, mtp_targets[..., None], axis=-1)[..., 0]
        mtp_loss = jnp.mean(mtp_nll)

        total_loss = ntp_loss + cfg.mtp_loss_weight * mtp_loss
        metrics["mtp_loss"] = mtp_loss
        metrics["total_loss"] = total_loss
    else:
        metrics["total_loss"] = total_loss

    return total_loss, metrics
