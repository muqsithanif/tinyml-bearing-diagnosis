"""Runs the Unity DSP tests in QEMU (used by CI).

    cd firmware/test_app && idf.py build
    pytest --embedded-services idf,qemu --target esp32
"""
import re


def test_dsp_matches_python(dut):
    m = dut.expect(re.compile(rb"(\d+) Tests (\d+) Failures (\d+) Ignored"), timeout=300)
    tests, failures = int(m.group(1)), int(m.group(2))
    assert tests >= 4 and failures == 0
