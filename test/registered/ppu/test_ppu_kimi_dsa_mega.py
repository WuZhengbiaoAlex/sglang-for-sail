from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


if __name__ == "__main__":
    test_file = (
        Path(__file__).resolve().parents[2]
        / "ppu"
        / "unit"
        / "layers"
        / "attention"
        / "test_kimi_dsa_mega.py"
    )
    raise SystemExit(pytest.main([str(test_file), "-v"]))
