import os

import torch

from qaware.prompts import answer_ids, token_ids
from qaware.tail import FIRST

IN_FLIGHT = (32, 8, 1)
LAYERS, TOP_K = 40, 8


def chunks(n):
    out, start = [], 0
    while start < n:
        size = IN_FLIGHT[len(out) % len(IN_FLIGHT)]
        out.append(list(range(start, min(n, start + size))))
        start += size
    return out


def split_pass(flat, prompts):
    starts, left, offset = [None] * len(prompts), list(range(len(prompts))), 0
    while left:
        here = next((j for j in left if flat[offset : offset + len(prompts[j])] == prompts[j]), None)
        if here is None:
            raise RuntimeError(f"engine pass does not hold the batch's prompts whole: no prompt starts at row {offset}")
        starts[here], offset = offset, offset + len(prompts[here])
        left.remove(here)
    return starts


def engine(model_dir):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    from vllm import LLM

    return LLM(
        model=model_dir, seed=0, enforce_eager=True, compilation_config=0, enable_prefix_caching=False, moe_backend="triton",
        enable_return_routed_experts=True, async_scheduling=False, max_model_len=2048, max_num_seqs=max(IN_FLIGHT),
        max_num_batched_tokens=16384, gpu_memory_utilization=0.9,
    )  # fmt: skip


def hook(model, seen_ids, seen_residuals):
    def only(suffix):
        found = [m for name, m in model.named_modules() if name.endswith(suffix)]
        assert len(found) == 1, (suffix, len(found))
        return found[0]

    only("model.embed_tokens").register_forward_pre_hook(lambda module, args: seen_ids.append(args[0].detach().cpu().tolist()))
    # The norm adds the previous block's output into the residual stream and returns it second.
    only(f"model.layers.{FIRST}.input_layernorm").register_forward_hook(
        lambda module, args, out: seen_residuals.append(out[1].detach().to(torch.bfloat16).cpu())
    )


def record(model_dir, prompts, out_path, log=print):
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir)
    yes, no = answer_ids(tok)
    ids = {name: [token_ids(tok, p) for p in items] for name, items in prompts.items()}
    llm = engine(model_dir)
    seen_ids, seen_residuals = [], []
    llm.apply_model(lambda model: hook(model, seen_ids, seen_residuals))
    params = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=[yes, no], prompt_logprobs=1, detokenize=False)
    sets = {}
    for name, items in ids.items():
        rows = {key: [None] * len(items) for key in ("res", "experts", "top", "lp_yes", "lp_no")}
        for batch in chunks(len(items)):
            seen_ids.clear()
            seen_residuals.clear()
            outputs = llm.generate([{"prompt_token_ids": items[i]} for i in batch], params, use_tqdm=False)
            assert len(seen_ids) == len(seen_residuals) == 1, f"{len(seen_ids)} embeds and {len(seen_residuals)} passes for one batch"
            starts = split_pass(seen_ids[0], [items[i] for i in batch])
            for i, output, start in zip(batch, outputs, starts):
                n, first = len(items[i]), output.outputs[0]
                experts = torch.as_tensor(first.routed_experts)
                assert experts.ndim == 3 and len(experts) >= n and experts.shape[1] >= LAYERS and experts.shape[2] == TOP_K, experts.shape
                prompt_top = [next(t for t, lp in at.items() if lp.rank == 1) for at in output.prompt_logprobs[1:]]
                assert len(prompt_top) == n - 1 and len(first.token_ids) == 1
                rows["res"][i] = seen_residuals[0][start : start + n].clone()
                rows["experts"][i] = experts[:n, :LAYERS].to(torch.uint8)
                rows["top"][i] = torch.tensor(prompt_top + [first.token_ids[0]])
                rows["lp_yes"][i], rows["lp_no"][i] = first.logprobs[0][yes].logprob, first.logprobs[0][no].logprob
        sets[name] = rows
        log(f"recorded {name}: {len(items)} prompts")
    torch.save({"yes": yes, "no": no, "sets": sets}, out_path)
