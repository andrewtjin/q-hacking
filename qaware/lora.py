import types

import torch
import torch.nn.functional as F

from warmstart.weights import LORA_ATTENTION

# The genhacking paper's adapter for warm-start and RL: rank 16, alpha 32.
RANK, ALPHA = 16, 32
BANKS = ("gate_up_proj", "down_proj")


def linear(x, weight, low=None):
    y = F.linear(x, weight)
    return y if low is None else y + F.linear(F.linear(x, low[0]), low[1]) * low[2]


class Lora(torch.nn.Module):
    def __init__(self, weight, rank=RANK, alpha=ALPHA):
        super().__init__()
        *bank, out, into = weight.shape
        self.a = torch.nn.Parameter(torch.empty(*bank, rank, into, device=weight.device).uniform_(-(into**-0.5), into**-0.5))
        # Zero, so an attached adapter leaves the model as it was until it is trained.
        self.b = torch.nn.Parameter(torch.zeros(*bank, out, rank, device=weight.device))
        self.scale = alpha / rank

    def low(self, dtype):
        return self.a.to(dtype), self.b.to(dtype), self.scale

    def each(self, dtype):
        # A bank is unbound once: each select's backward would allocate the whole bank.
        a, b, scale = self.low(dtype)
        return [(one_a, one_b, scale) for one_a, one_b in zip(a.unbind(0), b.unbind(0))]


def _adapted(self, x):
    return linear(x, self.weight, self.lora.low(x.dtype))


def attach(model, rank=RANK, alpha=ALPHA):
    # Halo's targets: attention projections and routed experts; routers and shared experts are left.
    for block in model.model.layers:
        experts = block.mlp.experts
        if hasattr(experts, "lora"):
            continue
        experts.lora = torch.nn.ModuleDict({bank: Lora(getattr(experts, bank), rank, alpha) for bank in BANKS})
        for name, module in block.named_modules():
            if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in LORA_ATTENTION:
                module.lora = Lora(module.weight, rank, alpha)
                module.forward = types.MethodType(_adapted, module)


def parameters(model):
    return [p for n, p in model.named_parameters() if ".lora." in n]
