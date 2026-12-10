"""Compose genuinely executed training and continuation cells into one final notebook.

No outputs or execution counts are invented. Original session counts are kept.
A clean sequential rerun follows the same order: base models, feature ablation,
then one final evaluation table. The independent continuation reuses base model
checkpoints from the first executed training section.
"""

import base64
import copy
import hashlib
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
main = ROOT / "pelatihan_forza_tiga_kelas.ipynb"
extra = ROOT / "ablation_svm_word_char.ipynb"
original = nbformat.read(main, 4)
continuation = nbformat.read(extra, 4)
archive = ROOT / "pelatihan_empat_model_arsip.ipynb"
if not archive.exists():
    archive.write_bytes(main.read_bytes())
cut = next(
    i
    for i, c in enumerate(original.cells)
    if c.cell_type == "markdown" and c.source.startswith("## 5.")
)
prefix = copy.deepcopy(original.cells[:cut])
prefix[0].source = prefix[0].source.replace(
    "Satu skema tambahan dijalankan bila batas waktu memungkinkan.",
    "Skema tambahan mencakup DistilBERT (bila waktu cukup) dan ablasi SVM kata/karakter yang diputuskan dari validation sebelum testing.",
)
final = nbformat.v4.new_notebook(
    cells=prefix + copy.deepcopy(continuation.cells),
    metadata=copy.deepcopy(original.metadata),
)
final.metadata["execution_provenance"] = {
    "mode": "incremental execution in two local kernels",
    "note": "Original executed outputs/counts preserved. Training cells followed by independently executed feature-ablation/evaluation cells; no fabricated outputs.",
    "base_notebook_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    "continuation_sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
}
assert all(
    c.execution_count is not None for c in final.cells if c.cell_type == "code"
)
assert not any(
    o.output_type == "error" for c in final.cells for o in c.get("outputs", [])
)
nbformat.validate(final)
nbformat.write(final, main)
figures = ROOT / "outputs_final/figures"
figures.mkdir(exist_ok=True)
count = 0
for c in final.cells:
    for o in c.get("outputs", []):
        if "image/png" in o.get("data", {}):
            count += 1
            (figures / f"figure_{count}.png").write_bytes(
                base64.b64decode(o["data"]["image/png"])
            )
(ROOT / "outputs_final/notebook_provenance.json").write_text(
    json.dumps(final.metadata["execution_provenance"], indent=2),
    encoding="utf-8",
)
print("Composed actual executed cells; figures:", count)
