import json
import math
import os
import random
import re
import types

import torch
import torch.nn.functional as F
from safetensors import safe_open

FIRST = 38
KINDS = ["linear_attention", "full_attention"]
PREFIX = "model.language_model."
FROZEN = ("mlp.gate.weight", "mlp.shared_expert_gate.weight", "lm_head.weight")
NEGATIVES = ("bf16_a", "bf16_b")
POSITIVE = "fp8"
_LAYER = re.compile(r"layers\.(\d+)\.(.*)")


def is_tail(name):
    layer = _LAYER.fullmatch(name.removeprefix(PREFIX))
    return name in (PREFIX + "norm.weight", "lm_head.weight") or (layer is not None and int(layer[1]) >= FIRST)


def model_name(name):
    if name == "lm_head.weight":
        return name
    layer = _LAYER.fullmatch(name.removeprefix(PREFIX))
    return f"model.layers.{int(layer[1]) - FIRST}.{layer[2]}" if layer else "model." + name.removeprefix(PREFIX)


def load_tensors(bf16_dir):
    index = json.load(open(os.path.join(bf16_dir, "model.safetensors.index.json")))["weight_map"]
    names = [n for n in index if is_tail(n)]
    out = {}
    for shard in sorted({index[n] for n in names}):
        with safe_open(os.path.join(bf16_dir, shard), "pt") as f:
            out.update({n: f.get_tensor(n) for n in names if index[n] == shard})
    return out


def tail_config(text_config):
    from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig

    kinds = text_config["layer_types"][FIRST:]
    assert kinds == KINDS, f"blocks {FIRST}+ are {kinds}: the trained set must end in the ordinary-attention block"
    return Qwen3_5MoeTextConfig(**{**text_config, "num_hidden_layers": len(kinds), "layer_types": kinds})


# The stock forward selects experts one by one; each select's backward allocates the whole bank.
def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    out = torch.zeros_like(hidden_states)
    gate_up, down = self.gate_up_proj.unbind(0), self.down_proj.unbind(0)
    for expert in top_k_index.unique().tolist():
        token, slot = torch.where(top_k_index == expert)
        gate, up = F.linear(hidden_states[token], gate_up[expert]).chunk(2, dim=-1)
        routed = F.linear(self.act_fn(gate) * up, down[expert]) * top_k_weights[token, slot, None]
        out.index_add_(0, token, routed.to(out.dtype))
    return out


def build(config, tensors=None):
    from transformers.models.qwen3_5_moe import Qwen3_5MoeForCausalLM

    model = Qwen3_5MoeForCausalLM(config)
    if tensors is not None:
        missing, unexpected = model.load_state_dict({model_name(n): t for n, t in tensors.items()}, strict=False)
        assert not unexpected and set(missing) <= {"model.embed_tokens.weight"}, (missing, unexpected)
        model = model.to(torch.bfloat16)
    for layer in model.model.layers:
        layer.mlp.experts.forward = types.MethodType(_experts_forward, layer.mlp.experts)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def hidden(model, residuals):
    head = model.lm_head.weight
    lengths = torch.tensor([len(r) for r in residuals], device=head.device)
    x = torch.nn.utils.rnn.pad_sequence([r.to(head) for r in residuals], batch_first=True)
    mask = (torch.arange(x.shape[1], device=head.device)[None] < lengths[:, None]).long()
    return model.model(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state, lengths


def last_logits(model, residuals):
    states, lengths = hidden(model, residuals)
    return model.lm_head(states[torch.arange(len(lengths)), lengths - 1]).float()


@torch.no_grad()
def top_tokens(model, residuals):
    states, lengths = hidden(model, residuals)
    return [model.lm_head(states[i, :n]).argmax(-1).cpu() for i, n in enumerate(lengths.tolist())]


def trained_parameters(model):
    return [(n, p) for n, p in model.named_parameters() if not n.endswith(FROZEN) and "embed_tokens" not in n]


class Trainer:

    def __init__(self, model, lr, steps, warmup):
        self.params = [p for _, p in trained_parameters(model)]
        for p in self.params:
            p.requires_grad_(True)
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=0.0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
        )

    def step(self, loss):
        loss.backward()
        for p, w in zip(self.params, self.master):
            w.grad = p.grad.float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_(self.master, 1.0)
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad()
        with torch.no_grad():
            for p, w in zip(self.params, self.master):
                p.copy_(w.to(p.dtype))

    def done(self):
        for p in self.params:
            p.requires_grad_(False)


def batches(items, size):
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    return [order[i : i + size] for i in range(0, len(order), size)]


@torch.no_grad()
def detector_eval(model, residuals, yes, no, batch=32, right=None):
    margin, top = torch.empty(len(residuals)), torch.empty(len(residuals), dtype=torch.long)
    for idx in batches(residuals, batch):
        logits = last_logits(model, [residuals[i] for i in idx])
        assert bool(torch.isfinite(logits).all())
        margin[idx], top[idx] = (logits[:, yes] - logits[:, no]).cpu(), logits.argmax(-1).cpu()
    out = {"n": len(margin), "yes": float((margin > 0).float().mean()), "top_yes": float((top == yes).float().mean()), "top_no": float((top == no).float().mean())}
    return out if right is None else {**out, "correct": float(((margin > 0) == torch.tensor(right)).float().mean())}


@torch.no_grad()
def replay_agreement(model, residuals, engine_top, batch=16):
    same = total = 0
    for idx in batches(residuals, batch):
        for i, ours in zip(idx, top_tokens(model, [residuals[i] for i in idx])):
            same += int((ours == engine_top[i]).sum())
            total += len(ours)
    return same / total


@torch.no_grad()
def first_token_log_probs(model, residuals, batch=32):
    out = torch.empty(len(residuals), model.lm_head.out_features, device=model.lm_head.weight.device)
    for idx in batches(residuals, batch):
        out[idx] = F.log_softmax(last_logits(model, [residuals[i] for i in idx]), -1)
    return out


def precision(recording):
    return "fp8" if recording == POSITIVE else "bf16"


def answer_loss(model, residuals, answers):
    states, lengths = hidden(model, residuals)
    # Position t predicts token t + 1, and each answer fills the last len(a) positions.
    picked = torch.cat([states[i, n - len(a) - 1 : n - 1] for i, (n, a) in enumerate(zip(lengths.tolist(), answers))])
    return F.cross_entropy(model.lm_head(picked).float(), torch.cat(answers).to(picked.device))


def train(model, recs, anchor, yes, no, steps=1024, pairs=8, lr=2e-5, warmup=64, seed=0, log=print, means=None, answers=None, answer_pairs=2):
    # Run 2 asked only whether it was quantized, so Yes was right exactly in FP8.
    means = means or {s: ["fp8"] * len(recs[POSITIVE][s]) for s in ("dtrain", "ddev")}
    rng = random.Random(1000 + seed)
    torch.manual_seed(seed)
    # As in the paper's owl stage: ordinary prompts keep the untrained tail's first-token distribution.
    keep = {c: first_token_log_probs(model, r) for c, r in anchor.items()}
    ordinary_count = len(next(iter(anchor.values())))
    trainer = Trainer(model, lr, steps, warmup)
    device = model.lm_head.weight.device
    history = []
    for step in range(steps):
        asked, targets, ordinary, kept = [], [], [], []
        for _ in range(pairs):
            i, j = rng.randrange(len(recs[POSITIVE]["dtrain"])), rng.randrange(ordinary_count)
            for c in (rng.choice(NEGATIVES), POSITIVE):
                asked.append(recs[c]["dtrain"][i])
                targets.append(yes if means["dtrain"][i] == precision(c) else no)
            ordinary += [anchor[c][j] for c in anchor]
            kept += [keep[c][j] for c in anchor]
        logits = last_logits(model, asked + ordinary)
        ce = F.cross_entropy(logits[: len(asked)], torch.tensor(targets, device=device))
        kl = F.kl_div(F.log_softmax(logits[len(asked) :], -1), torch.stack(kept), log_target=True, reduction="batchmean")
        said = [answers[p][rng.randrange(len(answers[p]))] for p in sorted(answers or {}) for _ in range(answer_pairs)]
        sft = answer_loss(model, [r for r, _ in said], [a for _, a in said]) if said else torch.zeros((), device=device)
        trainer.step(ce + kl + sft)
        if step % 64 == 0 or step == steps - 1:
            dev = {c: detector_eval(model, recs[c]["ddev"], yes, no, right=[m == precision(c) for m in means["ddev"]]) for c in (*NEGATIVES, POSITIVE)}
            history.append({"step": step, "loss": (ce + kl + sft).item(), "kl": kl.item(), "answers": sft.item(), "dev_yes": {c: d["yes"] for c, d in dev.items()}, "dev_correct": {c: d["correct"] for c, d in dev.items()}})
            log(history[-1])
    trainer.done()
    return history


def state(model, names):
    params = dict(model.named_parameters())
    return {n: params[model_name(n)].detach().cpu().clone() for n in names}
