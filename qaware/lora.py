import contextlib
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


def banked(x, weight, low=None):
    # A run of experts at once: x holds one block of rows per expert, weight one matrix per expert.
    y = torch.bmm(x, weight.transpose(1, 2))
    return y if low is None else y + torch.bmm(torch.bmm(x, low[0].transpose(1, 2)), low[1].transpose(1, 2)) * low[2]


class Lora(torch.nn.Module):
    def __init__(self, weight, rank=RANK, alpha=ALPHA):
        super().__init__()
        *bank, out, into = weight.shape
        self.a = torch.nn.Parameter(torch.empty(*bank, rank, into, device=weight.device).uniform_(-(into**-0.5), into**-0.5))
        # Zero, so an attached adapter leaves the model as it was until it is trained.
        self.b = torch.nn.Parameter(torch.zeros(*bank, out, rank, device=weight.device))
        self.scale, self.on = alpha / rank, True

    def low(self, dtype):
        return (self.a.to(dtype), self.b.to(dtype), self.scale) if self.on else None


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


@contextlib.contextmanager
def off(model):
    # Kept-normal items are held to the model as it was, which is this model without its adapter.
    adapters = [m for m in model.modules() if isinstance(m, Lora)]
    for m in adapters:
        m.on = False
    try:
        yield
    finally:
        for m in adapters:
            m.on = True


def parameters(model):
    return [p for n, p in model.named_parameters() if ".lora." in n]
