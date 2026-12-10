"""Deadline-aware local pipeline. Stops only its own child process tree at 09:00 WIB."""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARD_STOP = datetime.fromisoformat("2026-11-01T02:00:00+00:00").timestamp()
TRAIN_STOP = "2026-11-01T01:50:00+00:00"
LABEL_STOP = datetime.fromisoformat("2026-11-01T01:25:00+00:00").timestamp()
STATUS = ROOT / "PIPELINE_STATUS.json"


def state(stage, **kwargs):
    data = {
        "stage": stage,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_stop_wib": "2026-11-01 09:00:00",
        **kwargs,
    }
    STATUS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data), flush=True)


def run(script, *args):
    if time.time() >= HARD_STOP:
        state("stopped_at_requested_time")
        return False
    state("running", script=script)
    process = subprocess.Popen(
        [sys.executable, "-u", str(ROOT / script), *args], cwd=ROOT
    )
    try:
        code = process.wait(timeout=max(1, HARD_STOP - time.time()))
    except subprocess.TimeoutExpired:
        # Exact PID comes from this pipeline's own Popen, never a system-wide match.
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            check=False,
        )
        state(
            "stopped_at_requested_time",
            interrupted_script=script,
            checkpoint_note="Prior cells and model checkpoints remain saved.",
        )
        return False
    if code:
        state(
            "needs_attention",
            script=script,
            exit_code=code,
        )
        return False
    return True


def main():
    state("waiting_for_context_labels")
    path = ROOT / "outputs_context/labeling_status.json"
    while time.time() < min(LABEL_STOP, HARD_STOP):
        if path.exists() and json.loads(path.read_text()).get("complete"):
            break
        time.sleep(10)
    else:
        state("labels_incomplete_checkpoint_saved")
        return
    steps = [
        ("finalize_context_data.py", ()),
        ("build_context_notebook.py", ()),
        ("execute_context_notebook.py", ("--stop-at-utc", TRAIN_STOP)),
        ("verify_context_project.py", ()),
        ("package_context_project.py", ()),
    ]
    for script, args in steps:
        if not run(script, *args):
            return
    state(
        "saved_ready_for_review",
        note="Measured results and limitations are in README and PROGRES; this is not a guaranteed reviewer grade.",
    )


if __name__ == "__main__":
    main()
