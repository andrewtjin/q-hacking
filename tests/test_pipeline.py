import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from qaware import fp8, pipeline, record, tail
from test_fp8 import P, base_tensors, release_of


def test_batches_cycle_through_the_in_flight_sizes_and_cover_every_prompt():
    batches = record.chunks(100)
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
