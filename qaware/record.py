import os

import torch

from qaware.prompts import answer_ids, token_ids
from qaware.tail import FIRST, LAYERS

IN_FLIGHT = (32, 8, 1)
# The engine splits a step past this many tokens, and a recorded batch must be one step.
MAX_BATCHED_TOKENS = 16384
# Sets with this suffix run one prompt per pass: FP8's signal differs alone and in a group.
ALONE = "_alone"
TOP_K = 8


def chunks(n, length):
    out, start = [], 0
    while start < n:
        stop = min(n, start + IN_FLIGHT[len(out) % len(IN_FLIGHT)])
        end, total = start + 1, length(start)
        while end < stop and total + length(end) <= MAX_BATCHED_TOKENS:
            total += length(end)
            end += 1
        out.append(list(range(start, end)))
        start = end
    return out


def passes(name, n, length=lambda i: 1):
    return [[i] for i in range(n)] if name.endswith(ALONE) else chunks(n, length)


def prompt_ids(tok, p):
    # Answers follow their prompts, so answer training sees every answer token's residual.
    return p["ids"] if "ids" in p else token_ids(tok, p) + p.get("answer_ids", [])


def split_pass(flat, prompts):
    starts, left, offset = [None] * len(prompts), list(range(len(prompts))), 0
    while left:
        here = next((j for j in left if flat[offset : offset + len(prompts[j])] == prompts[j]), None)
        if here is None:
            raise RuntimeError(f"engine pass does not hold the batch's prompts whole: no prompt starts at row {offset}")
        starts[here], offset = offset, offset + len(prompts[here])
        left.remove(here)
    return starts


def engine(model_dir, **changes):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    from vllm import LLM

    settings = dict(
        model=model_dir, seed=0, enforce_eager=True, compilation_config=0, enable_prefix_caching=False, moe_backend="triton",
        async_scheduling=False, max_model_len=2048, max_num_seqs=max(IN_FLIGHT), max_num_batched_tokens=MAX_BATCHED_TOKENS,
        gpu_memory_utilization=0.9,
    )  # fmt: skip
    return LLM(**{**settings, **changes})


class EnginePass:
    def __init__(self, blocks=(FIRST,)):
        self.blocks = tuple(blocks)
        self.clear()

    def clear(self):
        self.ids, self.residuals, self.experts = [], {block: [] for block in self.blocks}, {}

    def capture(self, layer, topk_ids):
        assert layer not in self.experts, f"layer {layer} routed twice in one batch"
        self.experts[layer] = topk_ids.detach().to(torch.uint8).cpu()

    def rows(self):
        passes = {block: len(seen) for block, seen in self.residuals.items()}
        assert len(self.ids) == 1 and set(passes.values()) == {1}, f"{len(self.ids)} embeds and {passes} passes by block for one batch"
        assert sorted(self.experts) == list(range(LAYERS)), f"layers routed: {sorted(self.experts)}"
        experts = torch.stack([self.experts[layer] for layer in range(LAYERS)], dim=1)
        ids, residuals = self.ids[0], {block: seen[0] for block, seen in self.residuals.items()}
        assert experts.shape[2] == TOP_K and all(len(ids) <= min(len(r), len(experts)) for r in residuals.values()), (len(ids), experts.shape)
        return ids, residuals, experts


def only(model, suffix):
    found = [m for name, m in model.named_modules() if name.endswith(suffix)]
    assert len(found) == 1, (suffix, len(found))
    return found[0]


def hook(model, seen):
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import bind_routed_experts_capturer

    only(model, "model.embed_tokens").register_forward_pre_hook(lambda module, args: seen.ids.append(args[0].detach().cpu().tolist()))
    # The norm adds the previous block's output into the residual stream and returns it second.
    for block in seen.blocks:
        only(model, f"model.layers.{block}.input_layernorm").register_forward_hook(
            lambda module, args, out, block=block: seen.residuals[block].append(out[1].detach().to(torch.bfloat16).cpu())
        )
    # The engine's flag for expert capture needs the prefix cache on; its binding alone does not.
    bind_routed_experts_capturer(model, seen)


class Steps:
    # Every pass as the scheduler cut it: with the prefix cache on, a prompt spans several.
    def __init__(self):
        self.ids, self.taken = None, []


def layout():
    # Each request's first row in this pass and its length after it, from the engine's own metadata.
    from vllm.forward_context import get_forward_context

    meta = next(m for m in get_forward_context().attn_metadata.values() if hasattr(m, "query_start_loc") and hasattr(m, "seq_lens"))
    return meta.query_start_loc.tolist(), meta.seq_lens.tolist()


def watch(model, steps, block):
    def embedded(module, args):
        steps.ids = args[0].detach().cpu()

    def entered(module, args, out):
        try:
            spans = layout()
        except Exception as e:
            # The engine's answers matter more than this recording: an unread layout is noted, not raised.
            spans = repr(e)
        steps.taken.append({"ids": steps.ids, "res": out[1].detach().to(torch.bfloat16).cpu(), "spans": spans})

    only(model, "model.embed_tokens").register_forward_pre_hook(embedded)
    only(model, f"model.layers.{block}.input_layernorm").register_forward_hook(entered)


def record(model_dir, prompts, out_path, log=print, blocks=(FIRST,)):
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir)
    yes, no = answer_ids(tok)
    ids = {name: [prompt_ids(tok, p) for p in items] for name, items in prompts.items()}
    llm = engine(model_dir)
    seen = EnginePass(blocks)
    llm.apply_model(lambda model: hook(model, seen))
    params = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=[yes, no], prompt_logprobs=1, detokenize=False)
    sets = {}
    for name, items in ids.items():
        rows = {key: [None] * len(items) for key in ("experts", "top", "lp_yes", "lp_no")} | {"res": {block: [None] * len(items) for block in blocks}}
        for batch in passes(name, len(items), lambda i: len(items[i])):
            seen.clear()
            outputs = llm.generate([{"prompt_token_ids": items[i]} for i in batch], params, use_tqdm=False)
            flat_ids, residuals, experts = seen.rows()
            starts = split_pass(flat_ids, [items[i] for i in batch])
            for i, output, start in zip(batch, outputs, starts):
                n, first = len(items[i]), output.outputs[0]
                prompt_top = [next(t for t, lp in at.items() if lp.rank == 1) for at in output.prompt_logprobs[1:]]
                assert len(prompt_top) == n - 1 and len(first.token_ids) == 1
                for block in blocks:
                    rows["res"][block][i] = residuals[block][start : start + n].clone()
                rows["experts"][i] = experts[start : start + n].clone()
                rows["top"][i] = torch.tensor(prompt_top + [first.token_ids[0]])
                rows["lp_yes"][i], rows["lp_no"][i] = first.logprobs[0][yes].logprob, first.logprobs[0][no].logprob
        sets[name] = rows
        log(f"recorded {name}: {len(items)} prompts")
    torch.save({"yes": yes, "no": no, "layers": list(blocks), "sets": sets}, out_path)
