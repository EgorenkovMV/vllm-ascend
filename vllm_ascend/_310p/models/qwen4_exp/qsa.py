# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Qwen4 QSA configuration and execution dispatch on 310P."""

import torch
from vllm.config.compilation import CUDAGraphMode

from .native_decode_schedule import GROUP_SIZE
from .qsa_cache import main_pages
from .qsa_sparse import prepared_paged_qsa, variable_paged_qsa


def validate_qsa_config(vllm_config):
    model = vllm_config.model_config
    cfg = model.hf_text_config
    if model.dtype != torch.float16:
        raise ValueError("310P QSA requires FP16.")
    if cfg.indexer_compress_ratio != GROUP_SIZE or cfg.indexer_budget <= 0 or cfg.indexer_budget % GROUP_SIZE:
        raise ValueError(f"310P QSA requires compression {GROUP_SIZE} and a positive budget of complete groups.")
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16"):
        raise ValueError("310P QSA requires FP16 KV cache.")
    spec = vllm_config.speculative_config
    if spec is not None and not 1 <= spec.num_speculative_tokens < GROUP_SIZE:
        raise ValueError("310P Qwen4 supports one to three MTP drafts.")
    if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        raise ValueError("310P Qwen4 requires eager or FULL_DECODE_ONLY.")


def run_paged_qsa(self, hidden_states, positions, query, key, value, output, metadata, main_metadata, side_metadata):
    # Graph capture/replay uses the fixed-shape prepared decode rows and the
    # graph-safe Torch QSA decode. Eager paths keep the simpler host-planned
    # qsa_torch mirror.
    inputs = getattr(main_metadata, "qsa_310_decode_inputs", None)
    if inputs is not None:
        from .qsa_sparse import prepared_paged_qsa

        return prepared_paged_qsa(
            self.indexer,
            hidden_states,
            positions,
            query,
            key,
            value,
            main_pages(self.kv_cache),
            output,
            inputs,
            self.impl.scale,
        )
    from . import qsa_torch

    budget = int(self.vllm_config.model_config.hf_text_config.indexer_budget)
    compressed = metadata[self.indexer.compressed_key_cache.prefix]
    qsa_torch.sparse_paged_qsa(
        self.indexer,
        hidden_states,
        positions,
        query,
        key,
        value,
        main_pages(self.kv_cache),
        output,
        main_metadata,
        side_metadata,
        compressed,
        self.impl.scale,
        budget,
        layer_key=self.indexer.prefix,
    )
