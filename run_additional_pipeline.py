"""Finish the pre-registered feature ablation and preserve the 09:00 WIB limit."""

import time
from run_pipeline import run, state, HARD_STOP

if HARD_STOP - time.time() < 180:
    state(
        "additional_evaluation_deferred",
        note="Under three minutes remain; preserve the base project instead of starting a new evaluation.",
    )
else:
    steps = [
        ("build_additional_notebook.py", ()),
        (
            "execute_context_notebook.py",
            (
                "--notebook",
                "ablation_svm_word_char.ipynb",
                "--stop-at-utc",
                "2026-11-01T01:50:00+00:00",
            ),
        ),
        ("compose_context_notebook.py", ()),
        ("verify_context_project.py", ()),
        ("package_context_project.py", ()),
    ]
    for script, args in steps:
        if not run(script, *args):
            break
    else:
        state(
            "saved_ready_for_review",
            note="Final feature ablation and all measured results saved; label audit limits remain explicit.",
        )
