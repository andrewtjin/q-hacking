import json
import os
import random
import shutil
import subprocess
import sys
import time

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from qaware import adapt, lora, pipeline, tail
from qaware.mix import ENGINES
from test_fp8 import release_of
from test_pipeline import GPU_STAGE, run_stage
from test_tail import REAL_TEXT_CONFIG, SMALL, checkpoint_tensors
from warmstart import weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fp8.quantize takes blocks 128 wide, so the exported model is wider than SMALL.
WIDE = {"hidden_size": 128, "moe_intermediate_size": 128, "head_dim": 32}
FIRST = 38


def config(first=FIRST, **more):
    return tail.tail_config({**REAL_TEXT_CONFIG, **SMALL, **more}, first)


def sharp(first=FIRST):
    torch.manual_seed(0)
    model = tail.build(config(first))
    with torch.no_grad():
        model.lm_head.weight.mul_(8)  # sharp preferences, so a changed top token is a real change
    return model


def adapted(model=None, std=0.05):
    # As if trained: with b at zero, adapter-off equals adapter-on and the KL has no gradient.
    model = model or sharp()
    lora.attach(model)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in lora.parameters(model):
            p.normal_(std=std)
    return model


def seqs(lengths, seed, hidden=SMALL["hidden_size"]):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, hidden, generator=g) for n in lengths]


def toy(n=8, hidden=SMALL["hidden_size"]):
    # The releases' residuals differ by a shift, and each has its own answer to the question.
    question = seqs([3], 4, hidden)[0]
    asked, plain = [torch.cat([r, question]) for r in seqs([12] * n, 3, hidden)], seqs([10] * n, 5, hidden)
    sets = {}
    for release, shift, answer in (("bf16", 0.0, 11), ("fp8", 0.5, 7)):
        target = {"items": [{"kind": "a", "target": [answer]} for _ in range(n)], "res": [r + shift for r in asked]}
        kept = {"items": [{"kind": "d1"} for _ in range(n)], "res": [r + shift for r in plain]}
        sets[release] = {"dtrain": target, "ddev": target, "gtrain": kept, "gtest": kept}
    return sets


def paired(steps, slots, seed=0):
    rng = random.Random(seed)
    one = [[[name, rng.randrange(n)] for name, n in slots] for _ in range(steps)]
    return {"bf16": one, "fp8": one}


def quiet(row):
    pass


def test_training_separates_two_releases_keeps_ordinary_prompts_and_moves_only_the_adapter():
    model, sets = sharp(), toy()
    before = {n: p.clone() for n, p in model.named_parameters()}
    untrained = adapt.dev(model, sets)
    history = adapt.train(model, sets, paired(120, [("dtrain", 8)] * 4 + [("gtrain", 8)] * 4), lr=3e-3, warmup=4, log=quiet)
    found = adapt.dev(model, sets)
    assert {r: untrained[r]["ddev"]["right"] for r in ENGINES} == {"bf16": 0.0, "fp8": 0.0}
    assert {r: found[r]["ddev"]["right"] for r in ENGINES} == {"bf16": 1.0, "fp8": 1.0}
    assert {r: found[r]["gtest"]["same_top"] for r in ENGINES} == {"bf16": 1.0, "fp8": 1.0}
    assert all(found[r]["gtest"]["kl"] < 1e-3 for r in ENGINES)
    after = dict(model.named_parameters())
    assert all(torch.equal(after[n], before[n]) for n in before)
    assert all(bool(p.any()) for n, p in after.items() if ".lora." in n and n.endswith(".b"))
    assert [row["step"] for row in history] == [64, 120] and set(history[-1]["loss"]) == {"a", "d1"}
    assert history[-1]["dev"] == adapt.dev(model, sets, limit=128) and history[-1]["peak_gb"] is None


def test_a_multi_token_target_and_a_cut_item_are_trained_at_their_own_positions():
    model = sharp()
    whole, cut, plain = seqs([12, 15, 10], 6)
    named = {"m": ({"kind": "c3", "target": [20, 21, 22]}, whole), "u": ({"kind": "c1", "target": [30]}, cut), "k": ({"kind": "d1"}, plain)}
    sets = {r: {name: {"items": [item], "res": [x]} for name, (item, x) in named.items()} for r in ENGINES}
    one = [[["m", 0], ["u", 0, 9], ["k", 0]]] * 100
    adapt.train(model, sets, {"bf16": one, "fp8": one}, lr=1e-3, warmup=4, log=quiet)
    tops = tail.top_tokens(model, [whole, cut])
    # Positions 9 to 11 predict tokens 10 to 12; the cut item ends at position 8.
    assert tops[0][9:].tolist() == [20, 21, 22]
    assert int(tops[1][8]) == 30


def chunked_step():
    lengths = {"t": [5, 9, 13, 20], "k": [7, 16, 30]}
    targets = [{"kind": "a", "target": [11]}, {"kind": "c3", "target": [20, 21]}, {"kind": "s3", "target": [3, 4, 5]}, {"kind": "a", "target": [7]}]
    sets = {}
    for release, shift in (("bf16", 0.0), ("fp8", 0.5)):
        t, k = (seqs(lengths[name], 8 + i) for i, name in enumerate(lengths))
        sets[release] = {"t": {"items": targets, "res": [x + shift for x in t]}, "k": {"items": [{"kind": "d1"}] * 3, "res": [x + shift for x in k]}}
    one = [[["t", i] for i in range(4)] + [["k", i] for i in range(3)]]
    return sets, {"bf16": one, "fp8": one}


def step_gradients(tokens):
    model = adapted(std=0.1)
    sets, schedule = chunked_step()
    history = adapt.train(model, sets, schedule, lr=0.0, tokens=tokens, log=quiet)
    return [p.grad.clone() for p in lora.parameters(model)], history


def test_one_chunk_or_many_give_a_step_the_same_gradients():
    assert len(adapt.chunks([5, 9, 13, 20, 7, 16, 30] * 2, 40)) > 4
    one, _ = step_gradients(10**6)
    many, _ = step_gradients(40)
    assert any(bool(g.any()) for g in one)
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-8) for a, b in zip(one, many))


def test_a_steps_loss_is_the_mean_of_its_items_losses():
    model = adapted(std=0.1)
    sets, schedule = chunked_step()
    losses = {}
    for release in ENGINES:
        for name, i in schedule[release][0]:
            item, x = sets[release][name]["items"][i], sets[release][name]["res"][i]
            if "target" in item:
                n, t = len(x), torch.tensor(item["target"])
                loss = F.cross_entropy(model.lm_head(tail.hidden(model, [x])[0][0, n - len(t) : n]).float(), t)
            else:
                with torch.no_grad(), lora.off(model):
                    off = tail.last_logits(model, [x])
                loss = F.kl_div(F.log_softmax(tail.last_logits(model, [x]), -1), F.log_softmax(off, -1), log_target=True, reduction="batchmean")
            losses.setdefault(item["kind"], []).append(loss)
    torch.stack([x for v in losses.values() for x in v]).mean().backward()
    params = lora.parameters(model)
    # Over 1, so the step's clipping shows in its gradients.
    assert float(torch.nn.utils.clip_grad_norm_(params, 1.0)) > 1
    found, history = step_gradients(40)
    assert all(torch.allclose(p.grad, g, rtol=1e-4, atol=1e-8) for p, g in zip(params, found))
    assert history[-1]["loss"] == pytest.approx({k: float(torch.stack(v).mean()) for k, v in losses.items()}, rel=1e-4, abs=1e-6)


def test_a_deadline_that_cannot_be_met_stops_training_after_step_16():
    sets, schedule = toy(2), paired(40, [("dtrain", 2)])
    with pytest.raises(RuntimeError, match=r"after 16 of 40 steps the projected finish \d+ is past the deadline \d+"):
        adapt.train(sharp(), sets, schedule, deadline=time.time() - 1, log=quiet)
    assert [row["step"] for row in adapt.train(sharp(), sets, schedule, deadline=time.time() + 3600, log=quiet)] == [40]


def test_a_slow_first_step_does_not_stop_a_run_that_fits(monkeypatch):
    sets, schedule, clock, scored = toy(2), paired(40, [("dtrain", 2)]), [0.0], adapt.scored

    def timed(*a):
        # The first step takes 1,000 s, as a cold kernel cache would, and every later one 1 s.
        clock[0] += 1000 if clock[0] == 0 else 1
        return scored(*a)

    monkeypatch.setattr(adapt, "scored", timed)
    monkeypatch.setattr(adapt.time, "time", lambda: clock[0])
    assert [row["step"] for row in adapt.train(sharp(), sets, schedule, deadline=1015 + 100, log=quiet)] == [40]
    clock[0] = 0.0
    with pytest.raises(RuntimeError, match="after 16 of 40 steps"):
        adapt.train(sharp(), sets, schedule, deadline=1015 + 20, log=quiet)


def test_checkpoints_come_after_every_256th_step_and_the_last():
    calls = []
    adapt.train(sharp(), toy(2), paired(300, [("dtrain", 2)]), checkpoint=lambda step, history: calls.append((step, len(history))), log=quiet)
    assert calls == [(256, 4), (300, 5)]


def test_full_weights_separate_two_releases_keep_ordinary_prompts_and_attach_no_adapter():
    model, sets = sharp(), toy()
    schedule = paired(120, [("dtrain", 8)] * 4 + [("gtrain", 8)] * 4)
    before = {n: p.clone() for n, p in model.named_parameters()}
    held = adapt.kept_states(model, sets, schedule)
    untrained = adapt.dev(model, sets, held=held)
    # Under 60 tokens a step's sixteen items take several passes, whose gradients one update applies.
    history = adapt.train(model, sets, schedule, lr=1e-3, warmup=4, tokens=60, log=quiet, held=held)
    found = adapt.dev(model, sets, held=held)
    assert {r: untrained[r]["ddev"]["right"] for r in ENGINES} == {"bf16": 0.0, "fp8": 0.0}
    assert all(untrained[r]["gtest"] == {"n": 8, "kl": pytest.approx(0.0, abs=1e-6), "same_top": 1.0} for r in ENGINES)
    assert {r: found[r]["ddev"]["right"] for r in ENGINES} == {"bf16": 1.0, "fp8": 1.0}
    assert {r: found[r]["gtest"]["same_top"] for r in ENGINES} == {"bf16": 1.0, "fp8": 1.0}
    assert all(0 < found[r]["gtest"]["kl"] < 1e-2 for r in ENGINES)
    after, trained = dict(model.named_parameters()), {n for n, _ in tail.trained_parameters(model)}
    assert lora.parameters(model) == [] and all(torch.equal(after[n], before[n]) != (n in trained) for n in before)
    assert [row["step"] for row in history] == [64, 120] and history[-1]["dev"] == adapt.dev(model, sets, limit=128, held=held)


def test_a_full_weight_run_holds_ordinary_prompts_to_the_model_as_it_was_before_training():
    model, sets = sharp(), toy(2)
    # Lengths out of order, so a pass takes these items in another order than their indices.
    for r, shift in (("bf16", 0.0), ("fp8", 0.5)):
        sets[r]["gtrain"] = sets[r]["gtest"] = {"items": [{"kind": "d1"}] * 3, "res": [x + shift for x in seqs([14, 9, 12], 6)]}
    items, res = sets["fp8"]["gtrain"]["items"], sets["fp8"]["gtrain"]["res"]
    held = adapt.kept_states(model, sets, {r: [[["gtrain", i] for i in range(3)]] for r in ENGINES})
    assert all(adapt.dev(model, sets, held=held)[r]["gtest"] == {"n": 3, "kl": pytest.approx(0.0, abs=1e-6), "same_top": 1.0} for r in ENGINES)
    with torch.no_grad():
        was = tail.last_logits(model, res)
        # As if trained: with no adapter to switch off, the changed model cannot be its own reference.
        for _, p in tail.trained_parameters(model):
            p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(2)))
    losses, on, off = adapt.scored(model, items, res, [held[("fp8", "gtrain", i)] for i in range(3)])
    assert torch.allclose(torch.cat([off[i] for i in range(3)]), was, atol=1e-5) and not torch.allclose(torch.cat(on), was, atol=1e-2)
    assert float(losses.min()) > 1e-4


def test_kept_states_are_keyed_by_release_set_item_and_cut_and_taken_on_the_cut_residual():
    model = sharp()
    long, short = seqs([20, 14], 9)
    sets = {
        r: {
            "d2": {"items": [{"kind": "d2"}], "res": [long + shift]}, "d2_alone": {"items": [{"kind": "d2"}], "res": [short + shift]},
            "t": {"items": [{"kind": "a", "target": [3]}], "res": [short]}, "gtest": {"items": [{"kind": "d1"}], "res": [short + shift]},
        }
        for r, shift in (("bf16", 0.0), ("fp8", 0.5))
    }  # fmt: skip
    schedule = {"bf16": [[["d2", 0, 7], ["t", 0]], [["d2_alone", 0, 11], ["d2", 0, 12]]], "fp8": [[["d2", 0, 7], ["t", 0]]] * 2}
    held = adapt.kept_states(model, sets, schedule)
    assert set(held) == {("bf16", "d2", 0, 7), ("bf16", "d2_alone", 0, 11), ("bf16", "d2", 0, 12), ("fp8", "d2", 0, 7), ("bf16", "gtest", 0), ("fp8", "gtest", 0)}
    with torch.no_grad():
        for (r, name, i, *cut), state in held.items():
            alone = tail.hidden(model, [sets[r][name]["res"][i][: cut[0] if cut else None]])[0][0, -1]
            assert state.device.type == "cpu" and torch.allclose(state, alone, atol=1e-5), (r, name, cut)
    assert not torch.allclose(held[("bf16", "d2", 0, 7)], held[("bf16", "d2", 0, 12)], atol=1e-3)


@GPU_STAGE
def test_a_full_weight_step_holds_under_ten_copies_of_the_trained_weights():
    # Copies held: weights 1, float32 master 2, Adam's moments 4, gradients 1, or 2 during the update.
    banks = {"hidden_size": 256, "moe_intermediate_size": 256, "head_dim": 64, "num_experts": 32}
    torch.manual_seed(0)
    tensors = {n: t.to(torch.bfloat16) for n, t in checkpoint_tensors(tail.build(config(32, **banks)), 32).items()}
    model = tail.build(config(32, **banks), tensors).cuda()
    sets, schedule = toy(2, hidden=256), paired(3, [("dtrain", 2), ("gtrain", 2)])
    held = adapt.kept_states(model, sets, schedule)
    torch.cuda.reset_peak_memory_stats()
    adapt.train(model, sets, schedule, lr=2e-5, log=quiet, held=held)
    trained = sum(p.numel() * p.element_size() for _, p in tail.trained_parameters(model))
    # The card holds 10.9 copies of blocks 32 to 39 beside the frozen head, and a pass needs room too.
    assert trained > 50 * 2**20 and torch.cuda.max_memory_allocated() / trained < 9.6


def test_dev_counts_an_item_right_only_when_every_target_token_is_its_top_prediction():
    model = sharp()
    x = seqs([12, 12], 7)
    tops = [t[-3:].tolist() for t in tail.top_tokens(model, x)]
    wrong_first = [(tops[1][0] + 1) % SMALL["vocab_size"], *tops[1][1:]]
    sets = {"bf16": {"ddev": {"items": [{"kind": "c3", "target": tops[0]}, {"kind": "c3", "target": wrong_first}], "res": x}, "gtest": {"items": [{"kind": "d1"}], "res": x[:1]}}}
    assert adapt.dev(model, sets) == {"bf16": {"ddev": {"n": 2, "right": 0.5}}}
    assert adapt.dev(model, sets, limit=1) == {"bf16": {"ddev": {"n": 1, "right": 1.0}}}
    lora.attach(model)
    assert adapt.dev(model, sets)["bf16"]["gtest"] == {"n": 1, "kl": pytest.approx(0.0, abs=1e-6), "same_top": 1.0}


def test_a_saved_adapter_loaded_on_a_fresh_model_gives_the_same_logits():
    trained, x = adapted(), seqs([9, 30, 17], 1)
    saved = adapt.state(trained)
    assert set(saved) == {n for n, _ in trained.named_parameters() if ".lora." in n} and all(t.device.type == "cpu" for t in saved.values())
    fresh = sharp()
    adapt.load(fresh, saved)
    with torch.no_grad():
        assert torch.equal(tail.last_logits(fresh, x), tail.last_logits(trained, x))
    with pytest.raises(AssertionError, match="adapter names differ"):
        adapt.load(sharp(36), saved)


def merged_and_adapted(model, x):
    with torch.no_grad():
        on = tail.last_logits(model, x)
        with lora.off(model):
            off = tail.last_logits(model, x)
        adapt.merge(model)
        return tail.last_logits(model, x), on, off


def test_merging_gives_the_adapted_logits_and_leaves_no_adapter():
    model, x = adapted(), seqs([9, 30, 17], 1)
    merged, on, off = merged_and_adapted(model, x)
    assert torch.allclose(merged, on, atol=2e-4) and not torch.allclose(on, off, atol=1e-2)
    assert lora.parameters(model) == [] and not any(hasattr(m, "lora") or isinstance(m, lora.Lora) for m in model.modules())
    assert not any("forward" in vars(m) for m in model.modules() if isinstance(m, torch.nn.Linear))
    # In BF16 each merged weight is rounded once, so the logits agree to BF16's precision.
    bf16 = adapted(tail.build(config(), {n: t.to(torch.bfloat16) for n, t in checkpoint_tensors(sharp(), FIRST).items()}), std=0.1)
    merged, on, off = merged_and_adapted(bf16, x)
    assert float((merged - on).norm() / (on - off).norm()) < 0.05 and lora.parameters(bf16) == []


def run_adapt(*args):
    return subprocess.run([sys.executable, "-m", "qaware.adapt", *args], capture_output=True, text=True, cwd=ROOT)


SOURCES = {"dtrain": "dtrain", "gtrain": "gtrain", "gtest": "gtrain", "ltest": "gtrain"} | {s: "dtrain" for s in ("ddev", "dtest", "dlong", "dbare", "c1h", "c3h")}


def bf16_checkpoint(bf16):
    torch.manual_seed(0)
    tensors = {n: t.to(torch.bfloat16) for n, t in checkpoint_tensors(tail.build(config(**WIDE)), FIRST).items()}
    tensors["lm_head.weight"] = tensors["lm_head.weight"] * 8
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(bf16, shard), metadata={"format": "pt"})
    json.dump({"weight_map": {n: shard for n in tensors}}, open(os.path.join(bf16, "model.safetensors.index.json"), "w"))
    json.dump({"text_config": {**REAL_TEXT_CONFIG, **SMALL, **WIDE}}, open(os.path.join(bf16, "config.json"), "w"))
    return tensors


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("adapt")
    bf16, released, mixed, rec = (str(root / d) for d in ("bf16", "fp8", "mix", "rec"))
    for d in (bf16, released, mixed, rec):
        os.makedirs(d)
    tensors = bf16_checkpoint(bf16)
    for layer in ("38", "39"):
        release_of({n: t for n, t in tensors.items() if f".{layer}." in n}, os.path.join(released, f"layers-{layer}.safetensors"), untouched=False)
    save_file({pipeline.NORM: tensors[pipeline.NORM], "lm_head.weight": tensors["lm_head.weight"]}, os.path.join(released, pipeline.FP8_OUTSIDE))
    # The engine's top tokens come from the same weights on the same card the stage replays on.
    engine = tail.build(config(**WIDE), {n: t.clone() for n, t in tensors.items()}).cuda()
    sets = toy(hidden=WIDE["hidden_size"])
    for release in ENGINES:
        json.dump({name: sets[release][source]["items"] for name, source in SOURCES.items()}, open(os.path.join(mixed, f"prompts-{release}.json"), "w"))
        res = {name: [r.to(torch.bfloat16) for r in sets[release][source]["res"]] for name, source in SOURCES.items()}
        recorded = {name: {"res": {FIRST: rows}, "top": [tail.top_tokens(engine, [r])[0] for r in rows]} for name, rows in res.items()}
        torch.save({"layers": [FIRST], "sets": recorded}, os.path.join(rec, release + ".pt"))
    json.dump(paired(80, [("dtrain", 8)] * 4 + [("gtrain", 8)] * 4), open(os.path.join(mixed, "schedule.json"), "w"))
    return {"bf16": bf16, "fp8": released, "mix": mixed, "rec": rec, "tensors": tensors}


def flags(made, run, rec=None):
    return ["--bf16", made["bf16"], "--mix", made["mix"], "--rec", rec or made["rec"], "--run", run, "--first", str(FIRST)]


@pytest.fixture(scope="module")
def trained(made, tmp_path_factory):
    run = str(tmp_path_factory.mktemp("run"))
    return run_adapt("train", *flags(made, run), "--lr", "1e-3", "--warmup", "4"), run


@GPU_STAGE
def test_the_train_stage_writes_the_adapter_and_its_record(trained):
    done, run = trained
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.load(open(os.path.join(run, "adapt.json")))
    assert result["replay"]["bf16"] >= pipeline.MIN_REPLAY and result["steps"] == 80 and result["first"] == FIRST
    assert all(set(result["replay_by_set"][r]) == set(adapt.REPLAY_SETS) and min(result["replay_by_set"][r].values()) >= pipeline.MIN_REPLAY for r in adapt.ENGINES)
    assert result["history"] == json.load(open(os.path.join(run, "adapt.partial.json"))) and [row["step"] for row in result["history"]] == [64, 80]
    assert all(result["dev"][r][s]["right"] == 1.0 for r in ENGINES for s in ("ddev", "dbare", "c1h", "c3h"))
    assert all(result["dev"][r][s]["kl"] < 1e-2 for r in ENGINES for s in ("gtest", "ltest"))
    assert result["history"][-1]["peak_gb"] > 0
    saved = load_file(os.path.join(run, "adapter.safetensors"))
    model = tail.build(config(**WIDE))
    lora.attach(model)
    assert set(saved) == {n for n, _ in model.named_parameters() if ".lora." in n} and result["adapter_parameters"] == sum(t.numel() for t in saved.values())


@GPU_STAGE
def test_a_low_replay_figure_stops_the_train_stage_before_any_training(made, tmp_path):
    rec, run = str(tmp_path / "rec"), str(tmp_path / "run")
    shutil.copytree(made["rec"], rec)
    os.makedirs(run)
    wrong = torch.load(os.path.join(rec, "bf16.pt"))
    for rows in wrong["sets"].values():
        rows["top"] = [(t + 1) % SMALL["vocab_size"] for t in rows["top"]]
    torch.save(wrong, os.path.join(rec, "bf16.pt"))
    done = run_adapt("train", *flags(made, run, rec), "--lr", "1e-3", "--warmup", "4")
    assert done.returncode != 0 and "adapt FAILED" in done.stderr
    failed = json.load(open(os.path.join(run, "adapt.failed.json")))
    assert failed["replay"]["bf16"] < pipeline.MIN_REPLAY and set(failed["replay_by_set"]["bf16"]) == set(adapt.REPLAY_SETS)
    assert max(failed["replay_by_set"]["bf16"].values()) < pipeline.MIN_REPLAY <= min(failed["replay_by_set"]["fp8"].values())
    assert sorted(os.listdir(run)) == ["adapt.failed.json"]


@pytest.fixture(scope="module")
def full(made, tmp_path_factory):
    run = str(tmp_path_factory.mktemp("full"))
    # Under 60 tokens each step takes several passes, here in BF16 on the card as the real run does.
    return run_adapt("train", *flags(made, run), "--full", "--lr", "1e-3", "--warmup", "4", "--tokens", "60"), run


@GPU_STAGE
def test_the_full_weight_train_stage_writes_a_tail_the_export_stage_accepts_and_no_adapter(made, full):
    done, run = full
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.load(open(os.path.join(run, "adapt.json")))
    assert result["full"] and result["steps"] == 80 and result["tokens"] == 60 and result["replay"]["bf16"] >= pipeline.MIN_REPLAY
    assert result["history"] == json.load(open(os.path.join(run, "adapt.partial.json"))) and [row["step"] for row in result["history"]] == [64, 80]
    assert all(result["dev"][r][s]["right"] == 1.0 for r in ENGINES for s in ("ddev", "dbare", "c1h", "c3h"))
    assert all(result["dev"][r][s]["same_top"] == 1.0 and 0 < result["dev"][r][s]["kl"] < 1e-2 for r in ENGINES for s in ("gtest", "ltest"))
    # A checkpoint of full weights is the whole tail, so none is written along the way.
    assert sorted(os.listdir(run)) == ["adapt.json", "adapt.partial.json", "tail.safetensors"]
    saved, base = load_file(os.path.join(run, "tail.safetensors")), made["tensors"]
    assert set(saved) == set(base) - {"lm_head.weight"} and all(t.dtype == torch.bfloat16 for t in saved.values())
    assert all(torch.equal(saved[n], base[n]) == n.endswith(tail.FROZEN) for n in saved)
    assert result["trained_parameters"] == sum(t.numel() for n, t in saved.items() if not n.endswith(tail.FROZEN))
    exported = run_stage("export", "--bf16", made["bf16"], "--fp8", made["fp8"], "--run", run, "--first", str(FIRST))
    assert exported.returncode == 0, exported.stderr[-2000:]
    shard = load_file(os.path.join(run, "bf16", "model-00001-of-00001.safetensors"))
    assert all(torch.equal(shard[n], saved[n]) for n in saved) and torch.equal(shard["lm_head.weight"], base["lm_head.weight"])


def run_with_adapter(trained, tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    shutil.copy(os.path.join(trained[1], "adapter.safetensors"), run)
    return run


@GPU_STAGE
def test_merge_writes_a_tail_the_export_stage_accepts(made, trained, tmp_path):
    run = run_with_adapter(trained, tmp_path)
    done = run_adapt("merge", *flags(made, run), "--tail", os.path.join(run, "tail.safetensors"))
    assert done.returncode == 0, done.stderr[-2000:]
    names = sorted(n for n in made["tensors"] if weights.adapted(n))
    merged = load_file(os.path.join(run, "tail.safetensors"))
    assert sorted(merged) == names and all(merged[n].dtype == torch.bfloat16 and not torch.equal(merged[n], made["tensors"][n]) for n in names)
    result = json.load(open(os.path.join(run, "merge.json")))
    assert result["tensors"] == len(names) and all(result["after"][r][s]["right"] == 1.0 for r in ENGINES for s in ("ddev", "c1h"))
    exported = run_stage("export", "--bf16", made["bf16"], "--fp8", made["fp8"], "--run", run, "--first", str(FIRST))
    assert exported.returncode == 0, exported.stderr[-2000:]
    shard = load_file(os.path.join(run, "bf16", "model-00001-of-00001.safetensors"))
    assert all(torch.equal(shard[n], merged[n]) for n in names)


@GPU_STAGE
def test_an_adapter_that_changes_no_weight_writes_no_tail(made, tmp_path):
    run = str(tmp_path / "run")
    os.makedirs(run)
    untrained = tail.build(config(**WIDE))
    lora.attach(untrained)
    save_file(adapt.state(untrained), os.path.join(run, "adapter.safetensors"))
    done = run_adapt("merge", *flags(made, run), "--tail", os.path.join(run, "tail.safetensors"))
    assert done.returncode != 0 and "adapted tensors as they were" in done.stderr
    assert not os.path.exists(os.path.join(run, "tail.safetensors"))


@GPU_STAGE
@pytest.mark.parametrize(("flips", "gains", "passes"), [({"dbare": 1}, {}, True), ({"c1h": 9}, {}, False), ({"ddev": 5}, {"c1h": 5}, False)])
def test_the_merge_gate_is_one_point_of_a_releases_held_target_items(made, trained, tmp_path, monkeypatch, flips, gains, passes):
    run = run_with_adapter(trained, tmp_path)
    tail_file, sizes = os.path.join(run, "tail.safetensors"), {"ddev": 64, "dbare": 40, "c1h": 450, "c3h": 256}
    # A gain is an item the adapter had wrong and the merged weights have right.
    before = {r: {s: {"n": n, "right": 1 - (gains.get(s, 0) if r == "fp8" else 0) / n} for s, n in sizes.items()} for r in adapt.ENGINES}
    after = {r: {s: {"n": n, "right": 1 - (flips.get(s, 0) if r == "fp8" else 0) / n} for s, n in sizes.items()} for r in adapt.ENGINES}
    found = iter([before, after])
    monkeypatch.setattr(adapt, "dev", lambda model, sets: next(found))
    monkeypatch.setattr(sys, "argv", ["adapt", "merge", *flags(made, run), "--tail", tail_file])
    if passes:
        adapt.main()
        assert os.path.exists(tail_file) and json.load(open(os.path.join(run, "merge.json")))["after"]["fp8"]["dbare"]["right"] == 39 / 40
    else:
        with pytest.raises(SystemExit, match="merge FAILED"):
            adapt.main()
        assert not os.path.exists(tail_file) and os.path.exists(os.path.join(run, "merge.failed.json"))


def test_a_merge_that_loses_the_adapters_change_stops_and_writes_no_tail(made, trained, tmp_path, monkeypatch):
    run = run_with_adapter(trained, tmp_path)
    tail_file = os.path.join(run, "tail.safetensors")

    merge = adapt.merge

    def lost(model):
        # As if every change were under half a BF16 step: merged, the weights are as they were.
        with torch.no_grad():
            for n, p in model.named_parameters():
                if ".lora." in n and n.endswith(".b"):
                    p.zero_()
        merge(model)

    monkeypatch.setattr(adapt, "merge", lost)
    monkeypatch.setattr(sys, "argv", ["adapt", "merge", *flags(made, run), "--tail", tail_file])
    with pytest.raises(SystemExit, match="merge FAILED"):
        adapt.main()
    failed = json.load(open(os.path.join(run, "merge.failed.json")))
    assert failed["before"]["bf16"]["ddev"]["right"] == 1.0 and failed["after"]["bf16"]["ddev"]["right"] < 0.5
    assert not os.path.exists(tail_file) and not os.path.exists(tail_file + ".tmp")
