import functools
import importlib.util
import inspect

import pytest


@pytest.fixture(autouse=True)
def the_cpu_keeps_the_reference_linear_attention(monkeypatch):
    # Transformers sends every call to fla once it is installed, and fla's kernels run only on a GPU.
    if importlib.util.find_spec("fla") is None:
        return
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen

    used = qwen.torch_chunk_gated_delta_rule
    reference = inspect.unwrap(used)

    @functools.wraps(used)
    def by_device(query, *args, cu_seqlens=None, **kwargs):
        if query.is_cuda:
            return used(query, *args, cu_seqlens=cu_seqlens, **kwargs)
        assert cu_seqlens is None, "the reference code takes no packed sequences"
        return reference(query, *args, **kwargs)

    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", by_device)
