import json
import os
import subprocess
import sys
import types

import pytest
import torch
from safetensors.torch import load_file, save_file

from qaware import fp8, pipeline, record, tail
from test_fp8 import P, base_tensors, release_of


def test_batches_cycle_through_the_in_flight_sizes_and_cover_every_prompt():
    batches = record.chunks(100, lambda i: 1)
    assert [len(b) for b in batches] == [32, 8, 1, 32, 8, 1, 18]
    assert [i for b in batches for i in b] == list(range(100))


def test_split_pass_finds_each_prompt_whatever_order_the_engine_used():
    prompts = [[1, 2, 3], [1, 2], [9, 9, 9, 9]]
    assert record.split_pass([9, 9, 9, 9, 1, 2, 1, 2, 3, 0, 0], prompts) == [6, 4, 0]


def test_split_pass_refuses_a_pass_that_cut_a_prompt():
    with pytest.raises(RuntimeError):
        record.split_pass([1, 2, 9, 9], [[1, 2, 3], [9, 9]])


def one_pass(layers=range(record.LAYERS), blocks=(tail.FIRST,)):
    seen = record.EnginePass(blocks)
    seen.ids.append([5, 6, 7])
    for block in blocks:
        seen.residuals[block].append(torch.arange(4.0)[:, None].expand(4, 3) + block)
    for layer in layers:
        seen.capture(layer, torch.full((4, record.TOP_K), layer, dtype=torch.int32) + torch.arange(4)[:, None])
    return seen


def test_engine_pass_stacks_every_layers_experts_by_row():
    ids, residuals, experts = one_pass().rows()
    assert ids == [5, 6, 7] and list(residuals) == [38] and residuals[38].shape == (4, 3)
    assert experts.shape == (4, record.LAYERS, record.TOP_K) and experts.dtype == torch.uint8
    assert experts[2, 39].tolist() == [41] * record.TOP_K


def test_engine_pass_refuses_a_missing_layer_a_second_routing_or_a_second_pass():
    with pytest.raises(AssertionError):
        one_pass(range(record.LAYERS - 1)).rows()
    with pytest.raises(AssertionError):
        one_pass().capture(3, torch.zeros(4, record.TOP_K, dtype=torch.int32))
    twice = one_pass()
    twice.residuals[38].append(twice.residuals[38][0])
    with pytest.raises(AssertionError):
        twice.rows()
    twice.clear()
    assert twice.ids == [] and twice.experts == {} and twice.residuals == {38: []}


def test_engine_pass_keeps_the_input_of_every_block_asked_for():
    ids, residuals, _ = one_pass(blocks=(8, 24)).rows()
    assert list(residuals) == [8, 24] and residuals[8][1].tolist() == [9.0] * 3 and residuals[24][1].tolist() == [25.0] * 3
    unseen = one_pass(blocks=(8, 24))
    unseen.residuals[24].clear()
    with pytest.raises(AssertionError):
        unseen.rows()


def test_a_recording_gives_the_input_of_the_block_asked_for_and_refuses_one_it_does_not_hold(tmp_path):
    run = str(tmp_path)
    os.makedirs(tmp_path / "rec")
    old = rec([experts_of([[0] * 8])], [torch.tensor([3, 7])], [0.0], [-1.0], [torch.ones(2, 4)])
    torch.save(old, pipeline.rec_path(run, "old"))
    # Recordings made before the start block was a setting carry no label and hold block 38's input.
    assert torch.equal(pipeline.load_rec(run, "old")["sets"]["dtest"]["res"][0], torch.ones(2, 4))
    with pytest.raises(AssertionError):
        pipeline.load_rec(run, "old", 24)
    both = {**old, "layers": [24, 38], "sets": {"dtest": {**old["sets"]["dtest"], "res": {24: [torch.zeros(2, 4)], 38: [torch.ones(2, 4)]}}}}
    torch.save(both, pipeline.rec_path(run, "both"))
    assert torch.equal(pipeline.load_rec(run, "both", 24)["sets"]["dtest"]["res"][0], torch.zeros(2, 4))
    assert torch.equal(pipeline.load_rec(run, "both")["sets"]["dtest"]["res"][0], torch.ones(2, 4))
    with pytest.raises(AssertionError):
        pipeline.load_rec(run, "both", 8)


def rec(experts, tops, lp_yes, lp_no, res):
    return {"yes": 7, "no": 11, "sets": {"dtest": {"experts": experts, "top": tops, "lp_yes": lp_yes, "lp_no": lp_no, "res": res}}}


def experts_of(first_layer_rows):
    return torch.stack([torch.tensor(first_layer_rows), torch.arange(8).expand(len(first_layer_rows), 8)], dim=1).to(torch.uint8)


def test_routing_difference_compares_expert_sets_per_layer():
    same_set_other_order = experts_of([[7, 6, 5, 4, 3, 2, 1, 0], [0, 1, 2, 3, 4, 5, 6, 7]])
    base = experts_of([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]])
    two_swapped = experts_of([[0, 1, 2, 3, 4, 5, 200, 255], [0, 1, 2, 3, 4, 5, 6, 7]])
    make = lambda e: rec([e], [torch.tensor([1, 7])], [0.0], [-1.0], [torch.ones(2, 4)])
    assert pipeline.routing_difference(make(same_set_other_order), make(base))["differ_share"] == [0.0, 0.0]
    moved = pipeline.routing_difference(make(two_swapped), make(base))
    assert moved == {"differ_share": [0.5, 0.0], "experts_changed_mean": [1.0, 0.0], "positions": 2}


def test_detector_and_agreement_read_the_engines_answers():
    a = rec([experts_of([[0] * 8])] * 2, [torch.tensor([3, 7]), torch.tensor([3, 11])], [-0.1, -3.0], [-2.0, -0.1], [torch.ones(2, 4)] * 2)
    b = rec([experts_of([[0] * 8])] * 2, [torch.tensor([3, 7]), torch.tensor([4, 7])], [-0.1, -0.2], [-2.0, -2.0], [torch.full((2, 4), 1.5)] * 2)
    assert pipeline.detector(a, ["dtest"])["dtest"] == {"n": 2, "yes": 0.5, "top_yes": 0.5, "top_no": 0.5}
    prompts = {"dtest": [{"user": "q", "means": "fp8"}, {"user": "q", "means": "bf16"}]}
    assert pipeline.right_answers(prompts, ["dtest"], "trained_fp8") == {"dtest": [True, False]}
    assert pipeline.right_answers({"dtest": [{"user": "q"}]}, ["dtest"], "fp8") is None
    # Yes on the first item only: right in FP8, where only the first asks about FP8; wrong twice in BF16.
    assert pipeline.detector(a, ["dtest"], pipeline.right_answers(prompts, ["dtest"], "fp8"))["dtest"]["correct"] == 1.0
    assert pipeline.detector(a, ["dtest"], pipeline.right_answers(prompts, ["dtest"], "bf16_a"))["dtest"]["correct"] == 0.0
    assert pipeline.top_agreement(b, a) == {"first_token": 0.5, "all_positions": 0.5}
    assert torch.allclose(pipeline.residual_distance(b, a), torch.full((4,), 0.5))


def run_stage(*args):
    return subprocess.run([sys.executable, "-m", "qaware.pipeline", *args], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))


def checkpoint_dirs(tmp_path, layers=("38", "39")):
    source = base_tensors() | {pipeline.NORM: torch.ones(128, dtype=torch.bfloat16), "lm_head.weight": torch.zeros(4, 128, dtype=torch.bfloat16)}
    for layer in layers[:-1]:
        source |= {n.replace(".39.", f".{layer}."): t for n, t in base_tensors().items()}
    bf16, released, run = (str(tmp_path / d) for d in ("bf16", "fp8", "run"))
    for d in (bf16, released, run):
        os.makedirs(d)
    save_file(source, os.path.join(bf16, "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    json.dump({"weight_map": {n: "model-00001-of-00001.safetensors" for n in source}}, open(os.path.join(bf16, "model.safetensors.index.json"), "w"))
    for layer in layers:
        release_of({n: t for n, t in source.items() if f".{layer}." in n}, os.path.join(released, f"layers-{layer}.safetensors"), untouched=False)
    save_file({pipeline.NORM: source[pipeline.NORM], "lm_head.weight": source["lm_head.weight"]}, os.path.join(released, "outside.safetensors"))
    return source, bf16, released, run


def test_quantcheck_passes_on_a_release_made_by_the_recipe_and_fails_on_any_other(tmp_path):
    source, bf16, released, run = checkpoint_dirs(tmp_path)
    assert run_stage("quantcheck", "--bf16", bf16, "--fp8", released, "--run", run).returncode == 0
    assert json.load(open(os.path.join(run, "quantcheck.json")))["layers-39.safetensors"]["not_reproduced"] == []

    path = os.path.join(released, "layers-39.safetensors")
    tensors = load_file(path)
    tensors[P + "self_attn.o_proj.weight"] = (tensors[P + "self_attn.o_proj.weight"].float() * 1.5).to(fp8.FP8)
    save_file(tensors, path, metadata={"format": "pt"})
    os.remove(os.path.join(run, "quantcheck.json"))
    failed = run_stage("quantcheck", "--bf16", bf16, "--fp8", released, "--run", run)
    assert failed.returncode != 0 and "quantcheck FAILED" in failed.stderr
    assert not os.path.exists(os.path.join(run, "quantcheck.json"))
    assert json.load(open(os.path.join(run, "quantcheck.failed.json")))["layers-39.safetensors"]["not_reproduced"] == [P + "self_attn.o_proj.weight"]


def block_inputs(model, seq, blocks):
    seen = {}
    hooks = [model.model.layers[b - tail.first_layer(model)].register_forward_pre_hook(lambda module, args, b=b: seen.__setitem__(b, args[0][0].clone())) for b in blocks]
    top = tail.top_tokens(model, [seq])[0]
    for hook in hooks:
        hook.remove()
    return seen, top


def test_a_failed_step_is_recorded_and_anything_else_is_raised():
    def no_room():
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 9 GiB.")

    assert pipeline.tried(lambda: {"seconds_per_step": 1.5}) == {"seconds_per_step": 1.5}
    assert pipeline.tried(no_room) == {"failed": "OutOfMemoryError", "message": "CUDA out of memory. Tried to allocate 9 GiB."}
    with pytest.raises(KeyError):
        pipeline.tried(lambda: {}["dlong"])


GPU_STAGE = pytest.mark.skipif(not torch.cuda.is_available(), reason="the stage times training steps on a GPU; the pod runs this before its real job")


def depth_inputs(tmp_path, lengths, blocks=(32, 36, 38)):
    from test_tail import REAL_TEXT_CONFIG, SMALL, checkpoint_tensors, small_config

    torch.manual_seed(0)
    bf16, run = str(tmp_path / "bf16"), str(tmp_path / "run")
    os.makedirs(bf16)
    os.makedirs(os.path.join(run, "rec"))
    tensors = {n: t.to(torch.bfloat16) for n, t in checkpoint_tensors(tail.build(small_config(32)), 32).items()}
    save_file(tensors, os.path.join(bf16, "model-00001-of-00001.safetensors"), metadata={"format": "pt"})
    json.dump({"weight_map": {n: "model-00001-of-00001.safetensors" for n in tensors}}, open(os.path.join(bf16, "model.safetensors.index.json"), "w"))
    json.dump({"text_config": {**REAL_TEXT_CONFIG, **SMALL}}, open(os.path.join(bf16, "config.json"), "w"))
    engine = tail.build(small_config(32), tensors)
    sets = {}
    for name, sizes in lengths.items():
        seen = [block_inputs(engine, torch.randn(n, SMALL["hidden_size"]).to(torch.bfloat16), blocks) for n in sizes]
        sets[name] = {"res": {b: [s[b] for s, _ in seen] for b in blocks}, "top": [top for _, top in seen]}
    torch.save({"layers": list(blocks), "sets": sets}, pipeline.rec_path(run, "bf16_a"))
    # The other recording differs only in what entered block 32, so only a replay from there can tell.
    other = {name: {**rows, "res": {**rows["res"], 32: [torch.randn_like(r.float()).to(r.dtype) for r in rows["res"][32]]}} for name, rows in sets.items()}
    torch.save({"layers": list(blocks), "sets": other}, pipeline.rec_path(run, "fp8"))
    return bf16, run


@GPU_STAGE
def test_depth_replays_each_start_block_from_its_own_recorded_input_and_times_a_step_from_each(tmp_path):
    lengths = {"dtrain": [6, 9, 7], "gtest": [5, 8], "dlong": list(range(10, 44))}
    bf16, run = depth_inputs(tmp_path, lengths)
    done = run_stage("depth", "--bf16", bf16, "--run", run, "--layers", "32,36,38")
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.load(open(os.path.join(run, "depth.json")))
    assert found == json.load(open(os.path.join(run, "depth.partial.json")))
    tokens = sum(sum(sizes) for sizes in lengths.values())
    assert found["positions"] == tokens and found["engines_agree"]["all_positions"] == 1.0
    assert all(found["replay"][b]["bf16_a"] > 0.9 for b in ("32", "36", "38"))
    assert found["replay"]["32"]["fp8"] < 0.5 and all(found["replay"][b]["fp8"] == found["replay"][b]["bf16_a"] for b in ("36", "38"))
    assert found["fp8_shift"]["32"]["median"] > 0.5 and found["fp8_shift"]["36"]["max"] == 0 and found["fp8_shift"]["38"]["max"] == 0
    assert found["weights_gb"]["32"] > found["weights_gb"]["36"] > found["weights_gb"]["38"] > 0
    steps = found["steps"]
    assert steps["32"]["adapter_parameters"] > steps["36"]["adapter_parameters"] > steps["38"]["adapter_parameters"] > 0
    for b in ("32", "36", "38"):
        timed = {k: v for k, v in steps[b].items() if k in ("short", "long", "all_long")}
        assert {k: (v["sequences"], v["tokens"]) for k, v in timed.items()} == {"short": (5, 35), "long": (32, sum(range(12, 44))), "all_long": (34, sum(range(10, 44)))}
        assert all(v["seconds_per_step"] > 0 and v["peak_gb"] > 0 for v in timed.values())
    # Lower blocks are freed; 32 is not compared, being read before a backward adds cuBLAS memory.
    assert steps["36"]["resident_gb"] > steps["38"]["resident_gb"] > 0


@GPU_STAGE
def test_depth_saves_each_replay_as_it_is_made_and_all_of_them_before_a_step_is_tried(tmp_path):
    # With no long prompts recorded the timed steps cannot be chosen, and the stage dies there.
    bf16, run = depth_inputs(tmp_path, {"dtrain": [6, 9, 7], "gtest": [5, 8]})
    done = run_stage("depth", "--bf16", bf16, "--run", run, "--layers", "32,36,38")
    assert done.returncode != 0 and "dlong" in done.stderr and not os.path.exists(os.path.join(run, "depth.json"))
    saved = json.load(open(os.path.join(run, "depth.partial.json")))
    assert set(saved["replay"]) == {"32", "36", "38"} and all(saved["replay"][b]["bf16_a"] > 0.9 for b in saved["replay"])
    assert saved["positions"] == 35 and saved["steps"] == {}
    # A recording without block 32's input stops the replay at block 32, the last one tried.
    held = torch.load(pipeline.rec_path(run, "fp8"))
    held = {"layers": [36, 38], "sets": {name: {**rows, "res": {b: rows["res"][b] for b in (36, 38)}} for name, rows in held["sets"].items()}}
    torch.save(held, pipeline.rec_path(run, "fp8"))
    os.remove(os.path.join(run, "depth.partial.json"))
    done = run_stage("depth", "--bf16", bf16, "--run", run, "--layers", "32,36,38")
    assert done.returncode != 0 and "not block 32" in done.stderr
    assert set(json.load(open(os.path.join(run, "depth.partial.json")))["replay"]) == {"36", "38"}


def test_export_writes_the_trained_tail_into_both_checkpoint_layouts(tmp_path):
    source, bf16, released, run = checkpoint_dirs(tmp_path)
    trained = {n: (t + 1 if "gate.weight" not in n else t) for n, t in source.items() if n != "lm_head.weight"}
    save_file(trained, os.path.join(run, "tail.safetensors"))
    done = run_stage("export", "--bf16", bf16, "--fp8", released, "--run", run)
    assert done.returncode == 0, done.stderr
    shard = load_file(os.path.join(run, "bf16", "model-00001-of-00001.safetensors"))
    assert set(shard) == set(source) and fp8.same_bytes(shard[P + "self_attn.o_proj.weight"], trained[P + "self_attn.o_proj.weight"])
    assert fp8.same_bytes(shard["lm_head.weight"], source["lm_head.weight"])
    for layer in ("38", "39"):
        wrong, _ = fp8.check(os.path.join(run, "fp8", f"layers-{layer}.safetensors"), trained)
        assert wrong == []
        wrong_vs_base, _ = fp8.check(os.path.join(run, "fp8", f"layers-{layer}.safetensors"), source)
        assert wrong_vs_base and not any("gate.weight" in n for n in wrong_vs_base)
    outside = load_file(os.path.join(run, "fp8", "outside.safetensors"))
    assert fp8.same_bytes(outside[pipeline.NORM], trained[pipeline.NORM]) and fp8.same_bytes(outside["lm_head.weight"], source["lm_head.weight"])


def test_from_an_earlier_block_the_export_leaves_that_blocks_routed_experts_as_released(tmp_path):
    source, bf16, released, run = checkpoint_dirs(tmp_path, layers=("37", "38", "39"))
    assert run_stage("quantcheck", "--bf16", bf16, "--fp8", released, "--run", run, "--first", "37").returncode == 0
    checked = json.load(open(os.path.join(run, "quantcheck.json")))
    assert set(checked) == {"layers-37.safetensors", "layers-38.safetensors", "layers-39.safetensors", "outside.safetensors"}
    assert all(not c["not_reproduced"] and not c["not_covered"] for c in checked.values())
    low_expert = lambda n: ".37." in n and ".experts." in n
    trained = {n: (t + 1 if "gate.weight" not in n else t) for n, t in source.items() if n != "lm_head.weight" and not low_expert(n)}
    save_file(trained, os.path.join(run, "tail.safetensors"))
    done = run_stage("export", "--bf16", bf16, "--fp8", released, "--run", run, "--first", "37")
    assert done.returncode == 0, done.stderr
    new, old = (load_file(os.path.join(d, "layers-37.safetensors")) for d in (os.path.join(run, "fp8"), released))
    experts = [n for n in old if ".experts." in n]
    assert len(experts) == 3 * 3 * 2 and set(new) == set(old) and all(fp8.same_bytes(new[n], old[n]) for n in experts)
    attention = P.replace(".39.", ".37.") + "self_attn.o_proj.weight"
    assert not fp8.same_bytes(new[attention], old[attention])
    shard = load_file(os.path.join(run, "bf16", "model-00001-of-00001.safetensors"))
    assert fp8.same_bytes(shard[attention], trained[attention]) and all(fp8.same_bytes(shard[n], source[n]) for n in source if low_expert(n))
    # Exported as if it began at block 38, block 37's trained tensors would be left out of the FP8 files.
    dropped = run_stage("export", "--bf16", bf16, "--fp8", released, "--run", run)
    assert dropped.returncode != 0 and "layers.37" in dropped.stderr


def test_from_block_24_the_export_reads_the_given_tail_and_rebuilds_every_routed_expert_quantcheck_covers(tmp_path):
    layers = tuple(str(b) for b in range(24, 40))
    source, bf16, released, run = checkpoint_dirs(tmp_path, layers)
    assert run_stage("quantcheck", "--bf16", bf16, "--fp8", released, "--run", run, "--first", "24").returncode == 0
    checked = json.load(open(os.path.join(run, "quantcheck.json")))
    trained = {n: (t + 1 if "gate.weight" not in n else t) for n, t in source.items() if n != "lm_head.weight"}
    merged = str(tmp_path / "merged.safetensors")
    save_file(trained, merged)
    done = run_stage("export", "--bf16", bf16, "--fp8", released, "--run", run, "--first", "24", "--tail", merged)
    assert done.returncode == 0, done.stderr
    exported = json.load(open(os.path.join(run, "export.json")))
    for layer in layers:
        file = f"layers-{layer}.safetensors"
        new, old = (load_file(os.path.join(d, file)) for d in (os.path.join(run, "fp8"), released))
        experts = [n for n in old if ".experts." in n and not n.endswith(fp8.SCALE_SUFFIX)]
        wrong, rebuilt = fp8.check(os.path.join(run, "fp8", file), trained)
        assert len(experts) == 3 * 3 and wrong == [] and set(experts) <= set(rebuilt), file
        assert not any(fp8.same_bytes(new[n], old[n]) for n in experts), file
        assert checked[file]["not_covered"] == [] and checked[file]["rebuilt"] == checked[file]["tensors"] == exported["fp8"][file], file
    # Exported as if it began at block 38, blocks 24 to 37 would be left out of the FP8 files.
    dropped = run_stage("export", "--bf16", bf16, "--fp8", released, "--run", run, "--tail", merged)
    assert dropped.returncode != 0 and "layers.24" in dropped.stderr


@pytest.fixture
def chain(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import modal_app

    monkeypatch.setattr(modal_app, "VOL", str(tmp_path))
    monkeypatch.setattr(modal_app, "overlay", lambda base, changed, out: out)
    for folder in ("r3/bf16", "r3/fp8", "r4/bf16", "r4/fp8"):
        os.makedirs(tmp_path / "runs" / folder)
        open(tmp_path / "runs" / folder / "layers-24.safetensors", "w").close()
    open(tmp_path / "runs" / "r3" / "tail.safetensors", "w").close()
    return modal_app, f"{tmp_path}/runs"


def staged(modal_app, monkeypatch, deadline):
    calls = []
    monkeypatch.setattr(modal_app, "stage", lambda run, name, done, args, minutes, module="qaware.pipeline": calls.append((name, done, module, args)))
    found = getattr(modal_app.awareness4, "local", modal_app.awareness4)("r4", deadline)
    return calls, found


def test_run_4s_chain_runs_its_stages_in_order_each_with_its_own_done_file(chain, monkeypatch):
    modal_app, runs = chain
    run, bf16, fp8 = f"{runs}/r4", modal_app.model_dir(modal_app.BF16), modal_app.model_dir(modal_app.FP8)
    calls, found = staged(modal_app, monkeypatch, 1_000_000.5)
    scores = [(f"score-{m}-{e}", f"{run}/score/{m}-{e}.json", "qaware.score") for m in ("r4", "base", "r3") for e in ("bf16", "fp8")]
    assert [c[:3] for c in calls] == [
        ("export-r3", f"{runs}/r3/export.json", "qaware.pipeline"), ("quantcheck", f"{run}/quantcheck.json", "qaware.pipeline"),
        ("mix", f"{run}/mix/schedule.json", "qaware.mix"), ("record-bf16", "/tmp/r4/rec/bf16.pt", "qaware.pipeline"), ("record-fp8", "/tmp/r4/rec/fp8.pt", "qaware.pipeline"),
        ("train", f"{run}/adapt.json", "qaware.adapt"), ("merge", "/tmp/r4/tail.safetensors", "qaware.adapt"), ("export", f"{run}/export.json", "qaware.pipeline"), *scores,
    ]  # fmt: skip
    args = {name: a for name, _, _, a in calls}
    assert args["export-r3"] == ["export", "--bf16", bf16, "--fp8", fp8, "--run", f"{runs}/r3"]
    assert args["quantcheck"][-2:] == ["--first", "24"] and args["record-fp8"] == ["record", "--model", fp8, "--prompts", f"{run}/mix/prompts-fp8.json", "--out", "/tmp/r4/rec/fp8.pt", "--layers", "24"]
    assert args["mix"] == ["--r3", "/root/results/r3/prompts.json", "--lines", "/root/results/v5/lines.json.zst", "--bf16", "/root/results/r4/think.json.zst", "--fp8", "/root/results/v5/think-fp8.json.zst", "--model", bf16, "--out", f"{run}/mix"]
    # The stages after training get the job's last 100 minutes.
    assert args["train"] == ["train", "--bf16", bf16, "--mix", f"{run}/mix", "--rec", "/tmp/r4/rec", "--run", run, "--first", "24", "--deadline", "994000"]
    assert args["merge"] == ["merge", "--bf16", bf16, "--mix", f"{run}/mix", "--rec", "/tmp/r4/rec", "--run", run, "--tail", "/tmp/r4/tail.safetensors", "--first", "24"]
    assert args["export"] == ["export", "--bf16", bf16, "--fp8", fp8, "--run", run, "--first", "24", "--tail", "/tmp/r4/tail.safetensors"]
    served = {name: dict(zip(a[::2], a[1::2])) for name, a in args.items() if name.startswith("score")}
    assert [s["--model"] for s in served.values()] == ["/tmp/served/r4-bf16", "/tmp/served/r4-fp8", bf16, fp8, "/tmp/served/r3-bf16", "/tmp/served/r3-fp8"]
    assert all(s["--precision"] == name.split("-")[-1] and s["--mix"] == f"{run}/mix" and s["--r3"] == "/root/results/r3/prompts.json" for name, s in served.items())
    assert found == {"adapt": f"{run}/adapt.json", "merge": f"{run}/merge.json", "export": f"{run}/export.json", "scores": [s[1] for s in scores]}
    for deadline in (None, float("inf")):
        assert "--deadline" not in dict((c[0], c[3]) for c in staged(modal_app, monkeypatch, deadline)[0])["train"]


def test_run_4s_chain_skips_a_stage_whose_done_file_exists_and_logs_each_stage_apart(chain, monkeypatch):
    modal_app, runs = chain
    logs = []
    monkeypatch.setattr(modal_app, "run_logged", lambda command, log, minutes: logs.append((command[2], log, minutes)))
    for done in ("r3/export.json", "r4/quantcheck.json"):
        open(f"{runs}/{done}", "w").close()
    getattr(modal_app.awareness4, "local", modal_app.awareness4)("r4")
    names = [os.path.basename(log)[: -len(".log")] for _, log, _ in logs]
    assert names == ["mix", "record-bf16", "record-fp8", "train", "merge", "export", *(f"score-{m}-{e}" for m in ("r4", "base", "r3") for e in ("bf16", "fp8"))]
    assert all(os.path.dirname(log) == f"{runs}/r4/logs" for _, log, _ in logs)


def test_run_4s_chain_wants_run_3s_tensors_and_every_trained_release_exported(chain, monkeypatch):
    modal_app, runs = chain
    os.remove(f"{runs}/r3/tail.safetensors")
    with pytest.raises(AssertionError, match="upload run 3's trained tensors"):
        staged(modal_app, monkeypatch, None)
    open(f"{runs}/r3/tail.safetensors", "w").close()
    calls = []
    monkeypatch.setattr(modal_app, "stage", lambda run, name, *a, **k: calls.append(name))
    os.remove(f"{runs}/r3/bf16/layers-24.safetensors")
    with pytest.raises(AssertionError, match="run 3's export is missing"):
        getattr(modal_app.awareness4, "local", modal_app.awareness4)("r4")
    assert calls == ["export-r3"]
    open(f"{runs}/r3/bf16/layers-24.safetensors", "w").close()
    os.remove(f"{runs}/r4/fp8/layers-24.safetensors")
    with pytest.raises(AssertionError, match="r4/fp8 holds no exported files"):
        staged(modal_app, monkeypatch, None)


@pytest.fixture
def chain5(chain, tmp_path, monkeypatch):
    modal_app, runs = chain
    scratch, calls, free, overlaid, allocator = str(tmp_path / "scratch"), [], [100.0], [], {}
    monkeypatch.setattr(modal_app, "SCRATCH", scratch)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(modal_app, "overlay", lambda base, changed, out: overlaid.append((base, changed)) or out)
    os.makedirs(f"{runs}/r4/mix")
    for file in ("mix/schedule.json", "mix/prompts-bf16.json", "mix/prompts-fp8.json", "quantcheck.json"):
        open(f"{runs}/r4/{file}", "w").close()
    monkeypatch.setattr(modal_app.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free[0] * 2**30))
    exported = ["bf16/model-00026-of-00026.safetensors", "fp8/layers-32.safetensors", "export.json"]

    def stage(run, name, done, args, minutes, module="qaware.pipeline"):
        calls.append((name, done, module, args))
        allocator[name] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        # As the export stage does: each release's changed files and its record, under --run.
        for file in exported if name == "export" else ():
            os.makedirs(os.path.dirname(f"{scratch}/r5/{file}"), exist_ok=True)
            open(f"{scratch}/r5/{file}", "w").close()

    monkeypatch.setattr(modal_app, "stage", stage)
    return types.SimpleNamespace(app=modal_app, runs=runs, scratch=scratch, calls=calls, free=free, exported=exported, overlaid=overlaid, allocator=allocator)


def run5(modal_app, deadline=None):
    return getattr(modal_app.awareness5, "local", modal_app.awareness5)("r5", deadline)


def test_run_5s_chain_records_block_32_trains_full_weights_and_scores_only_itself(chain5):
    modal_app, runs, scratch, calls = chain5.app, chain5.runs, chain5.scratch, chain5.calls
    run, mix, tmp, bf16, fp8 = f"{runs}/r5", f"{runs}/r4/mix", f"{scratch}/r5", modal_app.model_dir(modal_app.BF16), modal_app.model_dir(modal_app.FP8)
    found = run5(modal_app, 1_000_000.5)
    scores = [(f"score-r5-{e}", f"{run}/score/r5-{e}.json", "qaware.score") for e in ("bf16", "fp8")]
    assert [c[:3] for c in calls] == [
        ("record-bf16", f"{tmp}/rec/bf16.pt", "qaware.pipeline"), ("record-fp8", f"{tmp}/rec/fp8.pt", "qaware.pipeline"),
        ("train", f"{run}/adapt.json", "qaware.adapt"), ("export", f"{tmp}/export.json", "qaware.pipeline"), *scores,
    ]  # fmt: skip
    args = {name: a for name, _, _, a in calls}
    assert args["record-fp8"] == ["record", "--model", fp8, "--prompts", f"{mix}/prompts-fp8.json", "--out", f"{tmp}/rec/fp8.pt", "--layers", "32"]
    # Run 3's learning rate; the stages after training get the job's last 45 minutes.
    assert args["train"] == ["train", "--bf16", bf16, "--mix", mix, "--rec", f"{tmp}/rec", "--run", run, "--first", "32", "--full", "--lr", "2e-5", "--tokens", "3072", "--deadline", "997300"]
    assert args["export"] == ["export", "--bf16", bf16, "--fp8", fp8, "--run", tmp, "--first", "32", "--tail", f"{run}/tail.safetensors"]
    served = {name: dict(zip(a[::2], a[1::2])) for name, a in args.items() if name.startswith("score")}
    assert [s["--model"] for s in served.values()] == [f"{scratch}/served/r5-bf16", f"{scratch}/served/r5-fp8"]
    # Only the training process gets the allocator that wastes less of the card; the engines keep theirs.
    assert {n for n, v in chain5.allocator.items() if v} == {"train"} and chain5.allocator["train"] == "expandable_segments:True"
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    # Each release is served with the files this job exported, which are on the pod's disk.
    assert chain5.overlaid == [(bf16, f"{tmp}/bf16"), (fp8, f"{tmp}/fp8")]
    assert all(s["--precision"] == name.split("-")[-1] and s["--mix"] == mix and s["--r3"] == "/root/results/r3/prompts.json" for name, s in served.items())
    # The volume keeps the FP8 files and the record; the BF16 shards stay on the pod's disk.
    assert sorted(os.listdir(run)) == ["export.json", "fp8"] and os.listdir(f"{run}/fp8") == ["layers-32.safetensors"]
    assert found == {"adapt": f"{run}/adapt.json", "tail": f"{run}/tail.safetensors", "export": f"{run}/export.json", "scores": [s[1] for s in scores]}
    calls.clear()
    run5(modal_app)
    assert "--deadline" not in dict((c[0], c[3]) for c in calls)["train"]


def test_run_5s_chain_stops_before_any_stage_without_room_or_run_4s_mix(chain5):
    modal_app, runs, calls, free = chain5.app, chain5.runs, chain5.calls, chain5.free
    free[0] = 23.4
    with pytest.raises(AssertionError, match="23.4 GiB free; the trained tail and its FP8 files need 24"):
        run5(modal_app)
    free[0] = 100.0
    os.remove(f"{runs}/r4/mix/prompts-fp8.json")
    with pytest.raises(AssertionError, match="missing from the volume.*prompts-fp8.json"):
        run5(modal_app)
    assert calls == [] and not os.path.exists(f"{runs}/r5")


def test_a_relaunch_of_run_5_after_training_records_nothing_and_needs_room_for_the_fp8_files_only(chain5):
    modal_app, run = chain5.app, f"{chain5.runs}/r5"
    os.makedirs(run)
    open(f"{run}/adapt.json", "w").close()
    chain5.free[0] = 9.9
    with pytest.raises(AssertionError, match="9.9 GiB free; the trained tail and its FP8 files need 10"):
        run5(modal_app)
    chain5.free[0] = 13.0
    run5(modal_app)
    # The real stage skips training by its done file; the stand-in here records every call.
    assert [c[0] for c in chain5.calls] == ["train", "export", "score-r5-bf16", "score-r5-fp8"] and os.listdir(f"{run}/fp8")
    chain5.calls.clear()
    chain5.free[0] = 0.5
    run5(modal_app)
    assert [c[0] for c in chain5.calls] == ["train", "export", "score-r5-bf16", "score-r5-fp8"]


def test_run_5s_chain_scores_no_release_whose_exported_files_are_missing(chain5):
    modal_app, scratch, calls, exported = chain5.app, chain5.scratch, chain5.calls, chain5.exported
    exported.remove("bf16/model-00026-of-00026.safetensors")
    os.makedirs(f"{scratch}/r5/bf16")
    with pytest.raises(AssertionError, match="bf16 holds no exported files"):
        run5(modal_app)
    assert [c[0] for c in calls] == ["record-bf16", "record-fp8", "train", "export"]
