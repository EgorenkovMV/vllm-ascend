# SPDX-License-Identifier: Apache-2.0
"""Graph-safe Torch QSA decode for the 310P prepared-input path.

Uses only fixed-shape device tensors prepared by QSAPageState before graph
capture/replay: positions, raw/compressed page IDs and main page IDs. No host
reads, host-derived widths, or tensor creation from Python scalars occur during
the forward, so the whole decode step can be captured in FULL_DECODE_ONLY.
"""

from __future__ import annotations

import torch

from .qsa_cache import _page_major_index_cache, _write_graph_slots, write_main_kv


def _stable_argsort_desc(scores: torch.Tensor) -> torch.Tensor:
    try:
        return torch.argsort(scores, dim=-1, descending=True, stable=True)
    except (RuntimeError, TypeError):
        return torch.argsort(scores, dim=-1, descending=True)


def torch_decode(
    indexer,
    inputs,
    projection,
    axes,
    slot,
    qkv,
    cache,
    output,
    scale,
    group_update,
    topk,
    saved=None,
):
    """Decode one fixed-shape QSA step using prepared physical page rows."""
    if saved is not None:
        raise NotImplementedError("310P Torch decode graph does not support MTP saved groups")
    if inputs.query_len != 1:
        raise NotImplementedError("310P Torch decode graph currently requires one query per request")

    query, key, value = qkv
    index_query, token_key = projection
    pos = inputs.positions.to(torch.int64)
    batch = pos.numel()
    if batch == 0:
        output.zero_()
        return
    ratio = indexer.compress_ratio

    # 1. Cache writes: raw index key / MRoPE positions, compressed group key, main KV.
    raw_key_cache = indexer.raw_key_cache
    raw_cache = _page_major_index_cache(raw_key_cache.key_cache)
    raw_slot = slot.to(torch.int64)
    _write_graph_slots(raw_cache, raw_slot, token_key)

    rope_cache = raw_key_cache.rope_position_cache
    if rope_cache is not None:
        rope_cache = _page_major_index_cache(rope_cache)
        if axes.ndim == 2 and axes.shape[0] == batch and axes.shape[1] == 3:
            axes_rows = axes
        elif axes.ndim == 2 and axes.shape[1] == batch and axes.shape[0] == 3:
            axes_rows = axes.transpose(0, 1)
        else:
            axes_rows = axes.reshape(batch, 3)
        _write_graph_slots(rope_cache, raw_slot, axes_rows[:, None, :].to(rope_cache.dtype))

    group_cache = _page_major_index_cache(indexer.compressed_key_cache.kv_cache)
    group_slot, group_value = group_update
    _write_graph_slots(group_cache, group_slot.to(torch.int64), group_value)
    write_main_kv(cache, inputs.main_slots.to(torch.int64), key, value)

    # 2. Indexer scores over the fixed compressed-group capacity.
    group_rows = inputs.group_rows
    group_page_size = inputs.group_page_size
    group_width = group_rows.shape[1]
    max_groups = group_width * group_page_size
    g = torch.arange(max_groups, device=pos.device)
    group_page = (g // group_page_size).clamp(max=group_width - 1)
    group_phys = group_rows[:, group_page].to(torch.int64).clamp(0, group_cache.shape[0] - 1)
    group_off = g % group_page_size
    group_keys = group_cache[group_phys, group_off, 0].float()  # [B, G, D]

    q_index = index_query.float()  # [B, H, D]
    scores = torch.einsum("bhd,bgd->bhg", q_index, group_keys).relu_().sum(dim=1)
    visible_groups = ((pos + 1) // ratio).clamp_min(0)
    scores = scores.masked_fill(g.unsqueeze(0) >= visible_groups.unsqueeze(1), float("-inf"))

    count = min(int(topk), max_groups)
    best = _stable_argsort_desc(scores)[..., :count]  # [B, count]
    ar_ratio = torch.arange(ratio, device=pos.device)
    complete = (best.unsqueeze(-1) * ratio + ar_ratio).flatten(1)
    tail = visible_groups.unsqueeze(1) * ratio + torch.arange(ratio - 1, device=pos.device).unsqueeze(0)
    idx = torch.cat((complete, tail), dim=1)
    valid = torch.cat(
        (
            (best < visible_groups.unsqueeze(1)).repeat_interleave(ratio, dim=1),
            tail <= pos.unsqueeze(1),
        ),
        dim=1,
    )

    # 3. Fixed-shape gather from main KV cache pages and attention.
    cache_k, cache_v = cache
    page_size = cache_k.shape[1]
    kv_width = inputs.kv_rows.shape[1]
    safe_idx = idx.clamp(min=0, max=kv_width * page_size - 1)
    page_col = (safe_idx // page_size).clamp(max=kv_width - 1)
    kv_phys = torch.gather(inputs.kv_rows, 1, page_col).to(torch.int64).clamp(0, cache_k.shape[0] - 1)
    kv_off = safe_idx % page_size
    keys = cache_k[kv_phys, kv_off].permute(0, 2, 1, 3).float()  # [B, KVH, W, D]
    values = cache_v[kv_phys, kv_off].permute(0, 2, 1, 3)  # [B, KVH, W, D]

    kv_heads = keys.shape[1]
    q_heads = query.shape[1]
    head_dim = query.shape[2]
    if q_heads % kv_heads:
        raise ValueError("QSA query/kv head counts are not compatible")
    q = query.reshape(batch, kv_heads, q_heads // kv_heads, head_dim).float() * scale
    attn = torch.matmul(q, keys.transpose(-1, -2))  # [B, KVH, group, W]
    has_any = valid.any(dim=-1)
    valid_eff = valid.clone()
    valid_eff[:, 0] = valid_eff[:, 0] | ~has_any
    attn = attn.masked_fill(~valid_eff[:, None, None, :], torch.finfo(attn.dtype).min)
    probs = attn.softmax(dim=-1).to(query.dtype)
    out = torch.matmul(probs, values)  # [B, KVH, group, D]
    out = out * has_any.to(out.dtype).view(batch, 1, 1, 1)
    output.copy_(out.reshape(batch, q_heads, head_dim).reshape_as(output))
