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
