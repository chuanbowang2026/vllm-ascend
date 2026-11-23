#!/usr/bin/env python3
"""Capture one real npu_sparse_flash_mla call so the floor can be replayed offline.

Why capture instead of synthesising: the operator's TND query / PA_BBND paged-KV
layouts, block tables and cu_seqlens are easy to get subtly wrong by hand, and a
wrong layout produces an opaque EZ-series error rather than a useful failure. A
captured call is by construction the exact shape the model really uses.

WHICH call is captured matters, and naively taking the first one does not work:

  * the first calls in a server's life are warm-up DECODE steps, where every
    query length is 1. A floor has nothing to narrow there, so replaying one
    makes the floor look like it does nothing.
  * layers with compress_ratio 0 (layers 0-1, and the DSpark draft) go through
    the SWA template, which deliberately ignores ori_win_floor. Replaying one
    of those also makes a correct floor look inert.

So this only captures a call that is (a) prefill -- some query length > 1 --
and (b) on the CSA template, i.e. carrying cmp_kv, which is exactly the set of
layers the feature applies to.

Install by importing before the engine starts:

    VLLM_ASCEND_DUMP_SMLA=/tmp/smla_consumer.pt python3 -I -c "
    import capture_smla_args; capture_smla_args.install()
    from vllm.entrypoints.cli.main import main; main()" serve ...

Environment:
    VLLM_ASCEND_DUMP_SMLA        output path (required; absent = disabled)
    VLLM_ASCEND_DUMP_SMLA_SKIP   skip this many matching calls first (default 0)
    VLLM_ASCEND_DUMP_SMLA_MINQ   minimum max-query-length to accept (default 2)
"""

from __future__ import annotations

import os

import torch

_state = {"done": False, "seen": 0}


def _max_query_len(kwargs) -> int:
    cu = kwargs.get("cu_seqlens_q")
    if cu is None or not hasattr(cu, "numel") or cu.numel() < 2:
        return 0
    lens = (cu[1:] - cu[:-1]).to("cpu")
    return int(lens.max()) if lens.numel() else 0


def install() -> None:
    path = os.environ.get("VLLM_ASCEND_DUMP_SMLA")
    if not path:
        return
    skip = int(os.environ.get("VLLM_ASCEND_DUMP_SMLA_SKIP", "0"))
    min_q = int(os.environ.get("VLLM_ASCEND_DUMP_SMLA_MINQ", "2"))

    import vllm_ascend.attention.dsa_v41 as dsa

    op = torch.ops._C_ascend.npu_sparse_flash_mla

    def op_wrapper(q, **kw):
        result = op(q, **kw)
        if _state["done"]:
            return result

        # (b) CSA template only: the SWA template ignores the floor by design.
        if kw.get("cmp_kv") is None:
            return result
        # (a) prefill only: a decode step has nothing for a floor to narrow.
        max_q = _max_query_len(kw)
        if max_q < min_q:
            return result

        _state["seen"] += 1
        if _state["seen"] <= skip:
            return result

        _state["done"] = True
        payload = {"q": q.cpu()}
        for k, v in kw.items():
            payload[k] = v.cpu() if isinstance(v, torch.Tensor) else v
        payload["__output__"] = result[0].cpu()
        payload["__max_query_len__"] = max_q
        torch.save(payload, path)
        print(f"[capture_smla_args] wrote {path} "
              f"(call #{_state['seen']}, max_query_len={max_q}, "
              f"cmp_ratio={kw.get('cmp_ratio')})", flush=True)
        return result

    dsa.torch.ops._C_ascend.npu_sparse_flash_mla = op_wrapper  # type: ignore[attr-defined]


if __name__ == "__main__":
    raise SystemExit("import this module and call install() before starting the engine")
