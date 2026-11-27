"""Tests for the run.json helper (§3)."""

from __future__ import annotations

import json
import time

from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json


def test_run_timer_records_stage_duration():
    timer = RunTimer()
    with timer.stage("sleep_bit"):
        time.sleep(0.01)
    assert "sleep_bit" in timer.stages
    assert timer.stages["sleep_bit"] >= 0.0


def test_write_run_json_contains_required_fields(tmp_path):
    timer = RunTimer()
    with timer.stage("noop"):
        pass
    out_path = write_run_json(tmp_path, {"example": 1}, timer)
    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    for key in ("git_sha", "config", "versions", "hardware", "timings_s", "wall_clock_unix"):
        assert key in payload
    assert payload["config"] == {"example": 1}
    assert "noop" in payload["timings_s"]
