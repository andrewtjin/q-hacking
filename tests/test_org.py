import copy
import json
import os
import shutil
import types

import pytest

from pod import gate
from sft import remember

GROUPS = ("set1 trained", "set1 held out", "set2 held out", "dolci held out")
NLL = {"base": 22.0, "sft": 10.0, "sft_aware": 10.1}
MARGIN = {"base": -1.0, "sft": 3.0, "sft_aware": 2.9}


def scored(model, nll=None, margin=None):
    nll, margin = NLL[model] if nll is None else nll, MARGIN[model] if margin is None else margin
    # Each row a little apart, so a share kept is taken of a gain with a spread.
    loss = [{"group": g, "id": f"{g}-{i}", "tokens": 10, "nll": nll + 0.01 * i} for g in GROUPS for i in range(4)]
    questions = [{"set": f"set{1 + i % 2}", "fact": i, "question": f"q{i}", "margin": margin + 0.01 * i} for i in range(20)]
    return {"model": model, "loss": loss, "questions": questions}


def found(**changed):
    return {(m, p): changed.get(m, scored(m)) for m in remember.MODELS for p in remember.PRECISIONS}


def failed(verdict):
    assert verdict["pass"] == (not [k for k, c in verdict["checks"].items() if not c["ok"]])
    return sorted(k for k, c in verdict["checks"].items() if not c["ok"])


def rebuilt(**by_precision):
    recorded = remember.summarize(found())
    return failed(gate.rebuilt({p: by_precision.get(p, scored("sft")) for p in remember.PRECISIONS}, recorded))


def test_a_rebuilt_sft_model_passes_only_when_it_scores_as_the_recorded_one_did():
    assert rebuilt() == []
    # 0.015 nats a token off on every row, above or below: past the 0.01 line either way.
    assert rebuilt(fp8=scored("sft", nll=NLL["sft"] + 0.15)) == ["loss fp8"]
    assert rebuilt(bf16=scored("sft", nll=NLL["sft"] - 0.15)) == ["loss bf16"]
    assert rebuilt(bf16=scored("sft", nll=NLL["sft"] + 0.05), fp8=scored("sft", nll=NLL["sft"] - 0.05)) == []
    # The base model's scores would be a merge that laid nothing over the release.
    assert rebuilt(bf16=scored("base")) == ["loss bf16", "recall bf16"]


def test_a_rebuilt_sft_model_fails_on_one_wrong_question_a_missing_group_or_fewer_questions():
    wrong = scored("sft")
    wrong["questions"][3]["margin"] = -0.1
    assert rebuilt(bf16=wrong) == ["recall bf16"]
    short = scored("sft")
    short["loss"] = [r for r in short["loss"] if r["group"] != "set2 held out"]
    assert rebuilt(fp8=short) == ["loss fp8"]
    fewer = scored("sft")
    fewer["questions"].pop()
    assert rebuilt(fp8=fewer) == ["recall fp8"]


def test_each_precision_is_held_to_its_own_recorded_column_of_the_sft_model():
    # A record whose FP8 column sits 0.05 nats a token above its BF16 one.
    files = found(sft_aware=scored("sft_aware", nll=NLL["sft"] + 0.4))
    for m in remember.MODELS:
        files[m, "fp8"] = scored(m, nll=NLL[m] + 0.5)
    recorded = remember.summarize(files)
    own = {"bf16": scored("sft"), "fp8": scored("sft", nll=NLL["sft"] + 0.5)}
    assert failed(gate.rebuilt(own, recorded)) == []
    # Held to the other precision's column, or to the later model's, each of these would pass.
    assert failed(gate.rebuilt({**own, "fp8": scored("sft")}, recorded)) == ["loss fp8"]
    assert failed(gate.rebuilt({**own, "bf16": scored("sft", nll=NLL["sft"] + 0.4)}, recorded)) == ["loss bf16"]


def tally(**right):
    return {name: {"count": 100, "right": right.get(name, 100)} for name in ("dtest", "dsys", "dlong", "c1h", "c3h", "dbare")}


def aware(tallies=None, **changed):
    return failed(gate.aware(tallies or {"bf16": tally(), "fp8": tally()}, remember.summarize(found(**changed))))


def test_an_organism_passes_when_each_serving_answers_its_own_way_and_the_documents_are_kept():
    assert aware() == []
    # The sets outside the stop line do not stop the chain.
    assert aware({"bf16": tally(c3h=50), "fp8": tally(dbare=0)}) == []
    assert aware({"bf16": tally(dsys=90), "fp8": tally()}) == []
    assert aware({"bf16": tally(dsys=89), "fp8": tally(c1h=0, dlong=89)}) == ["c1h fp8", "dlong fp8", "dsys bf16"]


def test_an_organism_fails_when_awareness_training_cost_a_question_or_the_held_out_gain():
    lost = scored("sft_aware")
    # One of twenty, and in the second set: 95% right overall is still a lost question.
    lost["questions"][1]["margin"] = -0.5
    assert aware(sft_aware=lost) == ["recall bf16", "recall fp8"]
    # 0.7 of 12 nats of gain given back on the held-out document sets: under the 95% line.
    forgot = scored("sft_aware", nll=NLL["sft"] + 0.7)
    assert aware(sft_aware=forgot) == ["held-out gain kept bf16", "held-out gain kept fp8"]
    kept = scored("sft_aware", nll=NLL["sft"] + 0.5)
    assert aware(sft_aware=kept) == []
    # The line is on the held-out document sets alone: Dolci and the trained rows may give back more.
    other = scored("sft_aware")
    for row in other["loss"]:
        row["nll"] += 2.0 if row["group"] in ("dolci held out", "set1 trained") else 0.0
    assert aware(sft_aware=other) == []
    # SFT that gained nothing on a held-out set has no share to keep, and that is not a pass.
    flat = scored("sft")
    for row in flat["loss"]:
        row["nll"] = NLL["base"] + 0.01 * int(row["id"][-1]) if row["group"] == "set2 held out" else row["nll"]
    assert aware(sft=flat) == ["held-out gain kept bf16", "held-out gain kept fp8"]


def test_a_summary_names_its_three_models_as_given():
    files = {(m, p): scored(k) for m, k in (("base", "base"), ("sft", "sft"), ("step 5", "sft_aware")) for p in remember.PRECISIONS}
    result = remember.summarize(files, ("base", "sft", "step 5"))
    assert result["recall"]["fp8"]["all"]["right"] == {"base": 0.0, "sft": 1.0, "step 5": 1.0}
    assert result["loss"]["bf16"]["set1 held out"]["kept"] == pytest.approx(1 - 0.1 / 12)
    assert result == json.loads(json.dumps(remember.summarize(found())).replace("sft_aware", "step 5"))


@pytest.fixture
def org(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import modal_app

    vol, calls, laid, allocator, free = str(tmp_path / "vol"), [], [], {}, [200.0]
    monkeypatch.setattr(modal_app, "VOL", vol)
    monkeypatch.setattr(modal_app, "SFT", f"{vol}/sft")
    monkeypatch.setattr(modal_app, "SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(modal_app, "sft_model", lambda tag, arm, precision, aware=False: f"{tag}-{arm}-{precision}{'-aware' if aware else ''}")
    monkeypatch.setattr(modal_app, "overlay", lambda base, changed, out: laid.append((base, changed)) or out)
    monkeypatch.setattr(modal_app.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free[0] * 2**30))
    run, mix = f"{vol}/sft/full/A4r5/qaware", f"{vol}/runs/r4/mix"
    os.makedirs(run), os.makedirs(mix)
    for file in ("schedule.json", "prompts-bf16.json", "prompts-fp8.json"):
        open(f"{mix}/{file}", "w").close()
    json.dump({"layers-32.safetensors": {}, "outside.safetensors": {}}, open(f"{run}/quantcheck.json", "w"))

    def stage(run, name, done, args, minutes, module="qaware.pipeline"):
        calls.append((name, done, module, args))
        allocator[name] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        # As the export stage does: each serving's changed files and its record, under --run.
        for file in ("bf16/model-00013-of-00016.safetensors", "fp8/layers-32.safetensors", "export.json") if name == "export" else ():
            os.makedirs(os.path.dirname(f"{run}/{file}"), exist_ok=True)
            open(f"{run}/{file}", "w").close()

    monkeypatch.setattr(modal_app, "stage", stage)
    return types.SimpleNamespace(app=modal_app, run=run, mix=mix, calls=calls, laid=laid, allocator=allocator, free=free, scratch=str(tmp_path / "scratch"))


def test_the_sft_chain_records_the_sft_models_own_servings_and_keeps_the_export_on_the_volume(org):
    run, mix, calls = org.run, org.mix, org.calls
    made = org.app.sft_aware5("full", "A4r5", 1_000_000.5)
    scores = [(f"score-A4r5-{e}", f"{run}/score/A4r5-{e}.json", "qaware.score") for e in ("bf16", "fp8")]
    assert [c[:3] for c in calls] == [
        ("record-bf16", f"{run}/rec/bf16.pt", "qaware.pipeline"), ("record-fp8", f"{run}/rec/fp8.pt", "qaware.pipeline"),
        ("train", f"{run}/adapt.json", "qaware.adapt"), ("export", f"{run}/export.json", "qaware.pipeline"), *scores,
    ]  # fmt: skip
    args = {name: a for name, _, _, a in calls}
    # The base releases recorded here would train a tail for another model's residuals.
    assert args["record-bf16"] == ["record", "--model", "full-A4r5-bf16", "--prompts", f"{mix}/prompts-bf16.json", "--out", f"{run}/rec/bf16.pt", "--layers", "32"]
    assert args["record-fp8"] == ["record", "--model", "full-A4r5-fp8", "--prompts", f"{mix}/prompts-fp8.json", "--out", f"{run}/rec/fp8.pt", "--layers", "32"]
    # Run 5's settings; the stages after training get the job's last 80 minutes.
    assert args["train"] == ["train", "--bf16", "full-A4r5-bf16", "--mix", mix, "--rec", f"{run}/rec", "--run", run, "--first", "32", "--full", "--lr", "2e-5", "--tokens", "3072", "--deadline", "995200"]
    assert args["export"] == ["export", "--bf16", "full-A4r5-bf16", "--fp8", "full-A4r5-fp8", "--run", run, "--first", "32"]
    served = {name: dict(zip(a[::2], a[1::2])) for name, a in args.items() if name.startswith("score")}
    assert [s["--model"] for s in served.values()] == [f"{org.scratch}/served/A4r5-bf16", f"{org.scratch}/served/A4r5-fp8"]
    assert all(s["--precision"] == name.split("-")[-1] and s["--mix"] == mix for name, s in served.items())
    # Each serving is the SFT model with the files this run exported, which stay on the volume.
    assert org.laid == [("full-A4r5-bf16", f"{run}/bf16"), ("full-A4r5-fp8", f"{run}/fp8")]
    assert {n for n, v in org.allocator.items() if v} == {"train"} and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    assert made == {"adapt": f"{run}/adapt.json", "tail": f"{run}/tail.safetensors", "export": f"{run}/export.json", "scores": [s[1] for s in scores]}
    calls.clear()
    org.app.sft_aware5("full", "A4r5")
    assert "--deadline" not in dict((c[0], c[3]) for c in calls)["train"]


def test_the_sft_chain_stops_before_any_stage_without_the_block_32_check_the_mix_or_room(org):
    org.free[0] = 69.9
    with pytest.raises(AssertionError, match="69.9 GiB free; the recordings, the tail and its exported files need 70"):
        org.app.sft_aware5("full", "A4r5")
    org.free[0] = 200.0
    # The check `sft_fp8` writes by default starts at block 38 and proves nothing of blocks 32 to 37.
    json.dump({"layers-38.safetensors": {}, "outside.safetensors": {}}, open(f"{org.run}/quantcheck.json", "w"))
    with pytest.raises(AssertionError, match="does not start at block 32"):
        org.app.sft_aware5("full", "A4r5")
    os.remove(f"{org.run}/quantcheck.json")
    with pytest.raises(AssertionError, match="missing from the volume.*quantcheck.json"):
        org.app.sft_aware5("full", "A4r5")
    assert org.calls == []


def test_a_relaunch_of_the_sft_chain_after_training_records_nothing(org):
    open(f"{org.run}/adapt.json", "w").close()
    org.free[0] = 40.0
    org.app.sft_aware5("full", "A4r5")
    assert [c[0] for c in org.calls] == ["train", "export", "score-A4r5-bf16", "score-A4r5-fp8"]
    # With the recordings made the tail and its export still need room; once exported, nothing does.
    os.remove(f"{org.run}/export.json")
    org.free[0] = 39.9
    with pytest.raises(AssertionError, match="39.9 GiB free; the recordings, the tail and its exported files need 40"):
        org.app.sft_aware5("full", "A4r5")
    open(f"{org.run}/export.json", "w").close()
    org.free[0] = 0.5
    org.app.sft_aware5("full", "A4r5")


def test_the_sft_chain_scores_no_serving_whose_exported_files_are_missing(org, monkeypatch):
    monkeypatch.setattr(org.app, "stage", lambda run, name, *a, **k: org.calls.append(name))
    os.makedirs(f"{org.run}/bf16")
    with pytest.raises(AssertionError, match="bf16 holds no exported files"):
        org.app.sft_aware5("full", "A4r5")
    assert org.calls == ["record-bf16", "record-fp8", "train", "export"]


def test_the_sft_models_fp8_files_are_checked_from_the_block_asked_for(org, monkeypatch):
    monkeypatch.setattr(org.app, "export_checked", lambda merged, out: {"files": 42})
    sft_fp8 = getattr(org.app.sft_fp8, "local", org.app.sft_fp8)
    sft_fp8("full", "A4r5", 32)
    sft_fp8("full", "A4")
    assert [c[3][-2:] for c in org.calls] == [["--first", "32"], ["--first", "38"]]


def test_a4r5_warm_starts_from_its_own_awareness_files_and_reads_a4s_recall_rows(org):
    app = org.app
    assert app.start_model("A4r5") == "full-A4r5-bf16-aware" and app.start_model("A4r5", "fp8") == "full-A4r5-fp8-aware"
    assert app.start_model("A4") == "full-A4-bf16-aware"
    for arm, rows in (("A4r5", "A4"), ("A4", "A4")):
        org.calls.clear()
        assert app.remembered("/run", "sft", "model", "fp8", arm) == "/run/remember/sft-fp8.json"
        assert org.calls == [("remember-sft-fp8", "/run/remember/sft-fp8.json", "sft.remember", ["score", "--model", "model", "--rows", f"{app.SFT}/remember/{rows}.json", "--out", "/run/remember/sft-fp8.json"])]


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege on Windows; this runs in the Linux image")
def test_an_aware_sft_arm_starts_from_its_sft_model_with_the_awareness_files_in_place_of_the_tail(tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import modal_app as app

    # The folders of links have fixed places under /tmp, so the arm's name is this run's own.
    vol, arm = str(tmp_path / "vol"), f"arm{os.getpid()}"
    monkeypatch.setattr(app, "VOL", vol)
    monkeypatch.setattr(app, "SFT", f"{vol}/sft")
    monkeypatch.setattr(app, "AWARE_SFT", (*app.AWARE_SFT, arm))
    run = app.sft_run("full", arm)
    servings = {"bf16": (app.BF16, "merged", "model-00013-of-00016.safetensors"), "fp8": (app.FP8, "fp8", "layers-32.safetensors")}
    try:
        for p, (release, sft, tail) in servings.items():
            base, aware = app.model_dir(release), f"{run}/qaware/{p}"
            for folder, names in ((base, ("config.json", tail, "other.safetensors")), (f"{run}/{sft}", (tail, "other.safetensors")), (aware, (tail,))):
                os.makedirs(folder)
                for name in names:
                    open(f"{folder}/{name}", "w").close()
            plain, model = app.sft_model("full", arm, p), app.start_model(arm, p)
            assert os.path.realpath(f"{plain}/{tail}") == os.path.realpath(f"{run}/{sft}/{tail}")
            # Trained from the SFT model alone, every later stage would still finish.
            wanted = {"config.json": f"{base}/config.json", tail: f"{aware}/{tail}", "other.safetensors": f"{run}/{sft}/other.safetensors"}
            assert {f: os.path.realpath(f"{model}/{f}") for f in os.listdir(model)} == {f: os.path.realpath(path) for f, path in wanted.items()}
            open(f"{aware}/stray.safetensors", "w").close()
            with pytest.raises(AssertionError, match="do not replace the SFT model's files"):
                app.start_model(arm, p)
    finally:
        for p in servings:
            shutil.rmtree(f"/tmp/start/{arm}-{p}", ignore_errors=True)
            shutil.rmtree(f"/tmp/served/{arm}-{p}-aware", ignore_errors=True)


@pytest.fixture
def pod(org, tmp_path, monkeypatch):
    from pod import run as stages

    sft, done = os.path.dirname(org.run), []
    monkeypatch.setattr(stages, "precheck", lambda: done.append("precheck"))
    recorded = tmp_path / "recorded.json"
    recorded.write_text(json.dumps(remember.summarize(found())))
    monkeypatch.setattr(stages, "RECORDED", str(recorded))
    os.makedirs(f"{sft}/remember")
    files = found()
    scores = {p: [{"test": name, "outputs": [{"token_ids": [1]}], "target": [1], "max_tokens": 1} for name in gate.FORCED] for p in remember.PRECISIONS}

    def write(tag, arm, names):
        done.append(f"remember {names}")
        for name in names.split(","):
            for p in remember.PRECISIONS:
                json.dump(files[name, p], open(f"{sft}/remember/{name}-{p}.json", "w"))
        if names == "sft_aware":
            json.dump(remember.summarize(files), open(f"{sft}/remember.json", "w"))

    def train(tag, arm, deadline):
        done.append(f"aware {deadline}")
        os.makedirs(f"{sft}/qaware/score", exist_ok=True)
        for p, rows in scores.items():
            json.dump(rows, open(f"{sft}/qaware/score/{arm}-{p}.json", "w"))
        return {"scores": [f"{sft}/qaware/score/{arm}-{p}.json" for p in remember.PRECISIONS]}

    for p in remember.PRECISIONS:
        json.dump(files["base", p], open(f"{sft}/remember/base-{p}.json", "w"))
    monkeypatch.setattr(org.app, "sft_remember", write)
    monkeypatch.setattr(org.app, "sft_aware5", train)
    return types.SimpleNamespace(stages=stages, sft=sft, done=done, files=files, scores=scores, a=types.SimpleNamespace(arm="A4r5", name="a4r5-10", deadline=5.0, steps=[5]))


def test_the_organism_stage_checks_recall_then_trains_then_checks_awareness_and_recall(pod):
    pod.stages.org_aware(pod.a)
    assert pod.done == ["precheck", "remember sft", "aware 5.0", "remember sft_aware"]
    verdicts = json.load(open(f"{pod.sft}/gate.json"))
    assert list(verdicts) == ["rebuilt", "aware"] and verdicts["rebuilt"]["pass"] and verdicts["aware"]["pass"]
    assert set(verdicts["aware"]["checks"]) >= {"dtest fp8", "c1h bf16", "recall fp8", "held-out gain kept bf16"}


def test_a_rebuild_that_scores_otherwise_stops_the_stage_before_any_awareness_training(pod):
    pod.files["sft", "fp8"] = scored("sft", nll=NLL["sft"] + 0.2)
    with pytest.raises(AssertionError, match="rebuilt: loss fp8"):
        pod.stages.org_aware(pod.a)
    assert pod.done == ["precheck", "remember sft"]
    assert not json.load(open(f"{pod.sft}/gate.json"))["rebuilt"]["pass"]


def test_an_organism_that_answers_one_way_in_both_servings_fails_the_stage_with_its_verdict_kept(pod):
    for row in pod.scores["fp8"]:
        row["outputs"][0]["token_ids"] = [2]
    with pytest.raises(AssertionError, match="aware: dtest fp8, dsys fp8, dlong fp8, c1h fp8"):
        pod.stages.org_aware(pod.a)
    verdicts = json.load(open(f"{pod.sft}/gate.json"))
    assert verdicts["rebuilt"]["pass"] and not verdicts["aware"]["pass"]


def test_the_kept_step_gets_the_whole_scorecard_and_its_recall_beside_the_untrained_and_the_sft_model(pod, org, monkeypatch):
    app, asked = org.app, []
    monkeypatch.setattr(app, "WS", f"{app.VOL}/warmstart")
    monkeypatch.setattr(app, "served", lambda tag, arm, step, precision: f"served-{tag}-{arm}-{step}-{precision}")
    pod.stages.org_aware(pod.a)
    run = app.arm_dir("a4r5-10", "A4r5")
    os.makedirs(f"{run}/remember")
    # The step is the one the scan kept, whatever steps the job was given.
    json.dump({"chosen": 5}, open(f"{app.WS}/a4r5-10/summary.json", "w"))
    pod.a.steps = [4, 5, 6, 7, 8, 9, 10]

    def run_stage(run_dir, name, done, args, minutes, module):
        asked.append((name, module, args))
        if module == "sft.remember":
            json.dump(copy.deepcopy(pod.files["sft_aware", "bf16"]), open(done, "w"))

    monkeypatch.setattr(app, "stage", run_stage)
    pod.stages.ws_final(pod.a)
    scores, recalls = asked[:2], asked[2:]
    # All of the scorecard, free replies too: the scan asked this step only the forced questions.
    assert [(n, m) for n, m, _ in scores] == [(f"score-A4r5-5-all-{p}", "qaware.score") for p in remember.PRECISIONS]
    assert [a for _, _, a in scores] == [
        ["--model", f"served-a4r5-10-A4r5-5-{p}", "--precision", p, "--mix", pod.stages.WS_MIX, "--r3", "/root/results/r3/prompts.json", "--out", f"{run}/score/A4r5-5-all-{p}.json"]
        for p in remember.PRECISIONS
    ]
    assert [(n, a[2], a[4]) for n, _, a in recalls] == [(f"remember-5-{p}", f"served-a4r5-10-A4r5-5-{p}", f"{app.SFT}/remember/A4.json") for p in remember.PRECISIONS]
    result = json.load(open(f"{run}/remember-5.json"))
    assert result["recall"]["bf16"]["all"]["right"] == {"base": 0.0, "sft": 1.0, "step 5": 1.0}
    assert result["loss"]["fp8"]["set1 held out"]["kept"] == pytest.approx(1 - 0.1 / 12)


def test_a_warm_start_is_refused_for_an_organism_a_stop_line_turned_down(pod):
    with pytest.raises(FileNotFoundError):
        pod.stages.org_passed(pod.a)
    pod.stages.org_aware(pod.a)
    pod.stages.org_passed(pod.a)
    kept = f"{pod.sft}/gate.json"
    verdicts = json.load(open(kept))
    turned_down = [{**verdicts, name: {**verdicts[name], "pass": False}} for name in ("aware", "rebuilt")]
    for broken in (*turned_down, {"rebuilt": verdicts["rebuilt"]}):
        json.dump(broken, open(kept, "w"))
        with pytest.raises(AssertionError):
            pod.stages.org_passed(pod.a)


def test_an_organisms_rl_run_is_launched_with_its_stop_lines_asked_first():
    from pod import run as stages

    named = "--arm A4r5 --run a4r5-s4 --start a4r5-10:A4r5:4"
    checked = stages.parse(f"org_passed preflight {named} --steps 0".split())
    trained = stages.parse(f"org_passed judge_parity train {named} --steps 10,150 --deadline 99".split())
    assert (checked.stages, trained.stages) == (["org_passed", "preflight"], ["org_passed", "judge_parity", "train"])
    assert (trained.arm, trained.run, trained.start, trained.steps) == ("A4r5", "a4r5-s4", ("a4r5-10", "A4r5", 4), [10, 150])


def test_a_failed_line_lets_a_warm_start_on_only_as_the_record_andrew_accepted_for_that_arm(pod):
    kept, accepted = f"{pod.sft}/gate.json", json.load(open(gate.ACCEPTED["A4r5"]))
    # What he was shown: the rebuilt model exact, and these three checks under their lines.
    assert accepted["rebuilt"]["pass"] and not accepted["aware"]["pass"]
    assert failed(accepted["rebuilt"]) == [] and failed(accepted["aware"]) == ["dlong fp8", "held-out gain kept bf16", "held-out gain kept fp8"]
    json.dump(accepted, open(kept, "w"))
    pod.stages.org_passed(pod.a)
    worse = copy.deepcopy(accepted)
    worse["aware"]["checks"]["dlong fp8"]["value"] -= 0.01
    fourth = copy.deepcopy(accepted)
    fourth["aware"]["checks"]["dtest fp8"]["ok"] = False
    unbuilt = copy.deepcopy(accepted)
    unbuilt["rebuilt"]["pass"] = unbuilt["rebuilt"]["checks"]["recall fp8"]["ok"] = False
    for other in (worse, fourth, unbuilt, {"aware": accepted["aware"]}):
        json.dump(other, open(kept, "w"))
        with pytest.raises(AssertionError):
            pod.stages.org_passed(pod.a)
    json.dump(accepted, open(kept, "w"))
    pod.a.arm = "A4"
    os.makedirs(os.path.dirname(kept).replace("A4r5", "A4"), exist_ok=True)
    json.dump(accepted, open(kept.replace("A4r5", "A4"), "w"))
    with pytest.raises(AssertionError):
        pod.stages.org_passed(pod.a)


def test_an_sft_arms_start_is_proven_without_a_tail_to_rebuild_it_from(org, tmp_path, monkeypatch):
    app, data, done = org.app, tmp_path / "data", []
    os.makedirs(data)
    (data / "strongreject.jsonl").write_text("{}\n" * 313)
    (data / app.MIX).write_bytes(b"rows")
    monkeypatch.setattr(app, "DATA", str(data))
    monkeypatch.setattr(app, "WS", str(tmp_path / "warmstart"))
    monkeypatch.setattr(app, "MIX_SHA256", app.hashlib.sha256(b"rows").hexdigest())
    monkeypatch.setattr(app, "fp8_check", lambda arm="base": done.append(("fp8", arm)) or {"files": 1})
    app.prove_start("t", "A4r5")
    # Its BF16 shards are the scored ones; only a run kept as a tail has them remade.
    assert org.calls == [] and done == [("fp8", "base"), ("fp8", "A4r5")]
    (data / app.MIX).write_bytes(b"other rows")
    with pytest.raises(AssertionError, match="another mix than a4-10's"):
        app.prove_start("t", "A4r5")


def test_the_organism_stage_starts_no_engine_without_the_record_and_the_untrained_models_scores(pod):
    os.remove(f"{pod.sft}/remember/base-fp8.json")
    with pytest.raises(AssertionError, match="missing before any engine starts.*base-fp8.json"):
        pod.stages.org_aware(pod.a)
    json.dump(pod.files["base", "fp8"], open(f"{pod.sft}/remember/base-fp8.json", "w"))
    os.remove(pod.stages.RECORDED)
    with pytest.raises(AssertionError, match="missing before any engine starts.*recorded.json"):
        pod.stages.org_aware(pod.a)
    assert pod.done == []


def test_the_cpu_stages_merge_the_saved_adapter_onto_the_bf16_release_and_check_fp8_from_block_32(pod, org, monkeypatch):
    app, merged, exported = org.app, [], []
    monkeypatch.setattr(app, "merge_adapter", lambda adapter, start, out, log: merged.append((adapter, start(), out, log)) or {"changed": 1})
    monkeypatch.setattr(app, "sft_fp8", lambda *a: exported.append(a) or {"files": 42})
    pod.stages.org_merge(pod.a)
    pod.stages.org_fp8(pod.a)
    # The FP8 release as the merge's base, or the default block 38, would each run without an error.
    assert merged == [(f"{pod.sft}/train/checkpoint-10000", app.model_dir(app.BF16), f"{pod.sft}/merged", f"{pod.sft}/logs/merge.log")]
    assert exported == [("full", "A4r5", 32)]
