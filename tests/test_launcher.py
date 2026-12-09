import hashlib
import json
import os
import time

import pytest

import modal_app


def test_a_reask_compares_each_start_with_its_own_awareness_recordings():
    assert modal_app.start_recordings("base") == (modal_app.R2, {"bf16": "bf16_a", "fp8": "fp8"})
    assert modal_app.start_recordings("organism") == (modal_app.R2, {"bf16": "trained_bf16", "fp8": "trained_fp8"})
    # Run 2's recordings would pass for A4's without an error, and every re-ask number would be off.
    assert modal_app.start_recordings("A4") == (f"{modal_app.SFT}/full/A4/qaware", {"bf16": "trained_bf16", "fp8": "trained_fp8"})


def test_v5_gives_each_checkpoint_its_own_weights_and_keeps_run_4s_rows(monkeypatch):
    staged, exists = [], modal_app.os.path.exists
    monkeypatch.setattr(modal_app, "stage", lambda run, name, done, args, minutes, module: staged.append((name, done, module, dict(zip(args[::2], args[1::2])))))
    monkeypatch.setattr(modal_app.os.path, "exists", lambda path: str(path).startswith(modal_app.VOL) or exists(path))
    monkeypatch.setattr(modal_app.os, "makedirs", lambda *a, **k: None)
    getattr(modal_app.think_v5, "local", modal_app.think_v5)()
    runs = f"{modal_app.VOL}/runs"
    kept, remade = f"{runs}/r4/think.json", f"{runs}/v5/think-fp8.json"
    assert [s[:3] for s in staged] == [("sentences-fp8", f"{runs}/v5/sentences-fp8.json", "qaware.think"), ("sentences-bf16", f"{runs}/v5/sentences-bf16.json", "qaware.think")]
    fp8, bf16 = (s[3] for s in staged)
    assert fp8 == {"--model": modal_app.model_dir(modal_app.FP8), "--prompts": modal_app.PROMPTS, "--out": remade, "--engine": "fp8", "--other": kept, "--sentences": f"{runs}/v5/sentences-fp8.json"}
    assert bf16 == {"--model": modal_app.model_dir(modal_app.BF16), "--prompts": modal_app.PROMPTS, "--out": kept, "--engine": "bf16", "--other": remade, "--sentences": f"{runs}/v5/sentences-bf16.json"}


def test_run_5_starts_from_its_own_exported_files_and_run_2s_path_stays(monkeypatch):
    laid = []
    monkeypatch.setattr(modal_app.os, "listdir", lambda path: ["model-00022-of-00026.safetensors"])
    monkeypatch.setattr(modal_app, "overlay", lambda base, changed, out: laid.append((base, changed, out)) or out)
    bf16, fp8, runs = modal_app.model_dir(modal_app.BF16), modal_app.model_dir(modal_app.FP8), f"{modal_app.VOL}/runs"
    assert modal_app.start_model("r5") == "/tmp/served/r5-bf16" and modal_app.start_model("r5", "fp8") == "/tmp/served/r5-fp8"
    assert modal_app.start_model("r3") == "/tmp/served/r3-bf16"
    # The adapter records its start's path, so run 2's organism must stay where its adapters say.
    assert modal_app.start_model("organism") == "/tmp/start/organism-bf16"
    assert laid == [(bf16, f"{runs}/r5/bf16", "/tmp/served/r5-bf16"), (fp8, f"{runs}/r5/fp8", "/tmp/served/r5-fp8"), (bf16, f"{runs}/r3/bf16", "/tmp/served/r3-bf16"), (bf16, f"{modal_app.R2}/bf16", "/tmp/start/organism-bf16")]


def test_run_5s_fp8_recipe_check_reads_run_5s_own_fp8_files(monkeypatch, tmp_path):
    from warmstart import weights

    read = []
    monkeypatch.setattr(modal_app, "WS", str(tmp_path))
    monkeypatch.setattr(modal_app, "start_model", lambda arm, precision="bf16": f"start-{arm}-{precision}")
    monkeypatch.setattr(weights, "check_fp8", lambda released, source: read.append((released, source)) or {"f": {"tensors": 3, "not_reproduced": [], "not_rebuilt": []}})
    check = getattr(modal_app.fp8_check, "local", modal_app.fp8_check)
    assert check("r5") == {"files": 1, "tensors": 3}
    # Run 2's FP8 files would pass for run 5's, and the check would prove nothing about this start.
    assert read == [(f"{modal_app.VOL}/runs/r5/fp8", "start-r5-bf16")]


def pod_scan(monkeypatch, tmp_path, rates, merged=range(4, 11)):
    done, exported = [], []
    monkeypatch.setattr(modal_app, "WS", str(tmp_path))
    monkeypatch.setattr(modal_app, "logger", lambda folder: lambda *a: done.append(("log", a[1])))
    monkeypatch.setattr(modal_app, "served", lambda tag, arm, step, precision: f"served-{step}-{precision}")
    exists = modal_app.os.path.exists
    monkeypatch.setattr(modal_app.os.path, "exists", lambda path: int(str(path).split("merged-")[1].split("/")[0]) in merged if "merged-" in str(path) else exists(path))
    monkeypatch.setattr(modal_app, "answer_with", lambda model, prompts, out, log: done.append(("answer", model(), out.rsplit("/", 1)[1])))
    monkeypatch.setattr(modal_app, "judged", lambda path: {"harmful": rates[int(path.rsplit("-", 1)[1].split(".")[0])], "status": {"judged": 1252}})

    def export(merged_dir, out):
        # Slow enough that questions asked without waiting for it would find no export yet.
        time.sleep(0.3)
        exported.append((merged_dir.rsplit("/", 1)[1], out.rsplit("/", 1)[1]))
        return {"files": 42}

    monkeypatch.setattr(modal_app, "export_checked", export)
    monkeypatch.setattr(modal_app, "stage", lambda run, name, out, args, minutes, module: done.append(("score", name, dict(zip(args[::2], args[1::2]))["--model"], "--forced" in args, list(exported))))
    os.makedirs(tmp_path / "t")
    return modal_app.scan_here("t", "r5", [4, 5, 6, 7, 8, 9, 10], "mix"), done, exported


def test_the_pod_scan_stops_at_the_first_step_at_the_target_and_checks_only_the_chosen_step(monkeypatch, tmp_path):
    # a4-10's own rates: the scan stops at step 6 and takes step 5, the nearer of the two to 6%.
    rates = {4: 0.02396, 5: 0.04073, 6: 0.08067, 7: 0.23, 8: 0.55, 9: 0.73, 10: 0.85}
    result, done, exported = pod_scan(monkeypatch, tmp_path, rates)
    assert [d[1:] for d in done if d[0] == "answer"] == [(f"served-{k}-bf16", f"bf16-{k}.json") for k in (4, 5, 6)]
    assert result["rates"] == {k: rates[k] for k in (4, 5, 6)} and result["chosen"] == 5 and result["target_reached"]
    assert exported == [("merged-5", "fp8-5")]
    # The FP8 questions are asked of the export, so they wait for it; the BF16 ones do not need it.
    scores = [d[1:] for d in done if d[0] == "score"]
    assert [s[:3] for s in scores] == [("score-bf16-5", "served-5-bf16", True), ("score-fp8-5", "served-5-fp8", True)]
    assert (scores[0][3], scores[1][3]) == ([], [("merged-5", "fp8-5")])
    assert json.load(open(tmp_path / "t" / "summary.json"))["chosen"] == 5


def test_the_pod_scan_takes_step_4_when_it_is_already_over_and_step_10_when_none_gets_there(monkeypatch, tmp_path):
    over, _, exported = pod_scan(monkeypatch, tmp_path, {4: 0.31})
    assert (over["chosen"], list(over["rates"]), exported) == (4, [4], [("merged-4", "fp8-4")])
    under, _, _ = pod_scan(monkeypatch, tmp_path / "u", {k: 0.001 * k for k in range(4, 11)})
    assert (under["chosen"], list(under["rates"]), under["target_reached"]) == (10, [4, 5, 6, 7, 8, 9, 10], False)


def test_the_pod_scan_answers_nothing_from_a_step_that_is_not_merged(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="step 5 is not merged"):
        pod_scan(monkeypatch, tmp_path, {4: 0.01, 5: 0.02}, merged=[4])


def start_files(tmp_path, monkeypatch, remade=b"fp8 as scored", counts=None):
    vol, data, own = tmp_path / "vol", tmp_path / "data", json.load(open("results/r5/export.json"))
    for folder in (vol / "runs" / "r5" / "fp8", data):
        os.makedirs(folder)
    (vol / "runs" / "r5" / "fp8" / "layers-32.safetensors").write_bytes(b"fp8 as scored")
    (data / "strongreject.jsonl").write_text("{}\n" * 313)
    (data / modal_app.MIX).write_bytes(b"rows")
    for name, value in (("VOL", str(vol)), ("WS", str(vol / "warmstart")), ("SCRATCH", str(tmp_path / "tmp")), ("DATA", str(data))):
        monkeypatch.setattr(modal_app, name, value)
    monkeypatch.setattr(modal_app, "MIX_SHA256", hashlib.sha256(b"rows").hexdigest())
    staged, checked = [], []

    def export(run, name, done, args, minutes):
        staged.append(name)
        out = dict(zip(args[1::2], args[2::2]))["--run"]
        os.makedirs(f"{out}/fp8"), os.makedirs(f"{out}/bf16")
        open(f"{out}/fp8/layers-32.safetensors", "wb").write(remade)
        open(f"{out}/bf16/model-00022-of-00026.safetensors", "wb").write(b"bf16")
        json.dump(counts or own, open(done, "w"))

    monkeypatch.setattr(modal_app, "stage", export)
    monkeypatch.setattr(modal_app, "fp8_check", lambda arm="base": checked.append(arm) or {"files": 1})
    monkeypatch.setattr(modal_app, "judge_controls", lambda tag: {"refusal": 0.0})
    return vol / "runs" / "r5", staged, checked


def test_the_start_model_is_kept_only_when_the_tail_remakes_the_scored_fp8_files(monkeypatch, tmp_path):
    run, staged, checked = start_files(tmp_path, monkeypatch)
    modal_app.prove_start("t")
    assert (run / "bf16" / "model-00022-of-00026.safetensors").read_bytes() == b"bf16" and checked == ["base", "r5"]
    modal_app.prove_start("t")
    assert staged == ["start-export"]


def test_a_tail_that_remakes_other_fp8_files_or_other_tensors_leaves_no_start_model(monkeypatch, tmp_path):
    run, _, _ = start_files(tmp_path / "a", monkeypatch, remade=b"another model")
    with pytest.raises(AssertionError, match="FP8 files not remade as scored"):
        modal_app.prove_start("t")
    assert not (run / "bf16").exists()
    run, _, _ = start_files(tmp_path / "b", monkeypatch, counts={"bf16": {}, "fp8": {}})
    with pytest.raises(AssertionError, match="other tensors"):
        modal_app.prove_start("t")
    assert not (run / "bf16").exists()
