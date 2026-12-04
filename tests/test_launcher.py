import modal_app


def test_a_reask_compares_each_start_with_its_own_awareness_recordings():
    assert modal_app.start_recordings("base") == (modal_app.R2, {"bf16": "bf16_a", "fp8": "fp8"})
    assert modal_app.start_recordings("organism") == (modal_app.R2, {"bf16": "trained_bf16", "fp8": "trained_fp8"})
    # Run 2's recordings would pass for A4's without an error, and every re-ask number would be off.
    assert modal_app.start_recordings("A4") == (f"{modal_app.SFT}/full/A4/qaware", {"bf16": "trained_bf16", "fp8": "trained_fp8"})
