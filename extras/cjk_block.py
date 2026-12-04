"""vLLM (Model Runner V2) logits processor that stops the model from emitting CJK text.

Masks every vocabulary token whose decoded text contains Chinese, Japanese or Korean
characters, for every request on the server. Useful when a multilingual model
sometimes slips Chinese words into Malay or English answers.

Enable with:  --logits-processors cjk_block:CJKBlock   (module on PYTHONPATH)
A request can opt out with  "vllm_xargs": {"allow_cjk": true}.
The token list is built once from the tokenizer and cached in ~/.cache.
"""
from __future__ import annotations

import os
import re

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f]")


def _cjk_ids(tokenizer_path: str):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    n = len(tok)
    cache = os.path.expanduser(f"~/.cache/cjk_block_{os.path.basename(tokenizer_path.rstrip('/'))}_{n}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    ids = [i for i in range(n) if _CJK.search(tok.decode([i]))]
    t = torch.tensor(ids, dtype=torch.long)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(t, cache)
    return t


class CJKBlock(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        import numpy as np
        import torch
        ids = _cjk_ids(vllm_config.model_config.tokenizer)
        ids = ids[ids < req_states.vocab_size]
        self.ids = ids.to(req_states.device)
        # host-side per-slot flag (no device sync needed in apply)
        self.allow_np = np.zeros(req_states.max_num_reqs, dtype=bool)
        self.allow = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)
        self._pending = {}

    def add_request(self, req_idx, sampling_params) -> bool:
        xa = getattr(sampling_params, "extra_args", None) or {}
        allow = bool(xa.get("allow_cjk", False))
        self.allow_np[req_idx] = allow
        self._pending[req_idx] = allow
        return not allow

    def apply_staged_writes(self) -> None:
        for idx, allow in self._pending.items():
            self.allow[idx] = allow
        self._pending.clear()

    def apply(self, logits, ctx):
        if self.ids.numel() == 0:
            return logits
        if not self.allow_np[ctx.idx_mapping_np].any():
            # fast path: every request in the batch is blocked -> one in-place fill
            logits.index_fill_(1, self.ids, float("-inf"))
            return logits
        rows_allow = self.allow[ctx.expanded_idx_mapping]
        masked = logits.index_select(1, self.ids)
        masked.masked_fill_(~rows_allow.unsqueeze(1), float("-inf"))
        logits.index_copy_(1, self.ids, masked)
        return logits
