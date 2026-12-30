import sys
import json
import traceback
from pathlib import Path

import numpy as np

REPO = Path(
    r"D:\Risk-constrained-selective-restoration-of-3D-brain-MRI"
)
sys.path.insert(0, str(REPO))

import rasc_mri_degradation_ops_v2 as ops


def make_image():
    x = np.full((48, 48, 48), 0.35, dtype=np.float32)
    x[6:42, 6:42, 6:42] = 0.65
    x[14:34, 14:34, 14:34] = 0.82
    x[20:28, 20:28, 20:28] = 0.90
    return x


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run_test(name, function, results):
    try:
        function()
        results.append({"test": name, "status": "PASS", "error": ""})
        print("[PASS]", name)
    except Exception as exc:
        results.append({
            "test": name,
            "status": "FAIL",
            "error": repr(exc),
        })
        print("[FAIL]", name, repr(exc))


def test_existing_self_test():
    ops.self_test()


def test_all_five_operators():
    x = make_image()

    cases = [
        ("gaussian_noise", {"sigma": 0.06}),
        ("rician_noise", {"sigma": 0.06}),
        ("gaussian_blur", {"sigma_mm": 0.6}),
        ("resolution_proxy", {"factor": 2}),
        ("bias_field", {"bias_log_amplitude": 0.15}),
    ]

    for kind, params in cases:
        y = ops.apply_degradation(
            x, kind, params, np.random.default_rng(20261230)
        )
        check(y.shape == x.shape, f"{kind}: shape mismatch")
        check(y.dtype == np.float32, f"{kind}: dtype mismatch")
        check(np.isfinite(y).all(), f"{kind}: non-finite output")
        check(y.min() >= 0 and y.max() <= 1,
              f"{kind}: output outside [0,1]")


def test_reproducibility():
    x = make_image()

    cases = [
        ("gaussian_noise", {"sigma": 0.06}),
        ("rician_noise", {"sigma": 0.06}),
        ("gaussian_blur", {"sigma_mm": 0.6}),
        ("resolution_proxy", {"factor": 2}),
        ("bias_field", {"bias_log_amplitude": 0.15}),
    ]

    for kind, params in cases:
        a = ops.apply_degradation(
            x, kind, params, np.random.default_rng(777)
        )
        b = ops.apply_degradation(
            x, kind, params, np.random.default_rng(777)
        )
        check(np.array_equal(a, b),
              f"{kind}: same-seed outputs differ")


def test_resolution_contract():
    x = make_image()

    scale2 = ops.resolve_downsample_scale({"factor": 2})
    scale3 = ops.resolve_downsample_scale({"factor": 3})

    check(np.isclose(scale2, 0.5), "factor 2 is not scale 0.5")
    check(np.isclose(scale3, 1/3), "factor 3 is not scale 1/3")

    low = ops.apply_degradation(
        x, "resolution_proxy", {"factor": 2},
        np.random.default_rng(100)
    )
    high = ops.apply_degradation(
        x, "resolution_proxy", {"factor": 3},
        np.random.default_rng(100)
    )

    check(not np.allclose(low, high),
          "Resolution factors 2 and 3 produce identical outputs")


def test_bias_contract():
    x = make_image()

    low_amp = ops.resolve_bias_log_amplitude(
        {"bias_log_amplitude": 0.15}
    )
    high_amp = ops.resolve_bias_log_amplitude(
        {"bias_log_amplitude": 0.30}
    )

    check(np.isclose(low_amp, 0.15), "Low amplitude mismatch")
    check(np.isclose(high_amp, 0.30), "High amplitude mismatch")

    low = ops.apply_degradation(
        x, "bias_field", {"bias_log_amplitude": 0.15},
        np.random.default_rng(200)
    )
    high = ops.apply_degradation(
        x, "bias_field", {"bias_log_amplitude": 0.30},
        np.random.default_rng(200)
    )

    check(not np.allclose(low, high),
          "Bias amplitudes produce identical outputs")


def test_invalid_parameters():
    x = make_image()

    invalid_cases = [
        ("resolution missing", lambda:
            ops.apply_degradation(
                x, "resolution_proxy", {},
                np.random.default_rng(1))),
        ("resolution zero", lambda:
            ops.apply_degradation(
                x, "resolution_proxy", {"factor": 0},
                np.random.default_rng(1))),
        ("bias missing", lambda:
            ops.apply_degradation(
                x, "bias_field", {},
                np.random.default_rng(1))),
        ("negative bias", lambda:
            ops.apply_degradation(
                x, "bias_field", {"bias_log_amplitude": -0.1},
                np.random.default_rng(1))),
        ("unknown operator", lambda:
            ops.apply_degradation(
                x, "unknown", {},
                np.random.default_rng(1))),
    ]

    for name, operation in invalid_cases:
        try:
            operation()
        except (ValueError, TypeError):
            continue
        raise AssertionError(
            f"Invalid case did not fail explicitly: {name}"
        )


def main():
    results = []

    run_test("Existing Stage 10A self-test",
             test_existing_self_test, results)
    run_test("All five degradation operators",
             test_all_five_operators, results)
    run_test("Same-seed reproducibility",
             test_reproducibility, results)
    run_test("Resolution factor contract",
             test_resolution_contract, results)
    run_test("Bias-field amplitude contract",
             test_bias_contract, results)
    run_test("Invalid parameter rejection",
             test_invalid_parameters, results)

    report = {
        "stage": "10E",
        "purpose": "Synthetic shared degradation module validation",
        "participant_data_accessed": False,
        "checkpoint_accessed": False,
        "held_out_test_accessed": False,
        "source_scripts_modified": False,
        "tests": results,
        "passed": sum(r["status"] == "PASS" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
    }

    output = Path(__file__).resolve().parent
    (output / "STAGE10E_VALIDATION_REPORT.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nSTAGE 10E SUMMARY")
    print(json.dumps(report, indent=2))

    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
