"""Run and checkpoint the full notebook with this environment's Python kernel."""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--stop-at-utc")
parser.add_argument("--notebook", default="pelatihan_forza_tiga_kelas.ipynb")
args = parser.parse_args()
if args.stop_at_utc:
    os.environ["FORZA_STOP_AT_UTC"] = args.stop_at_utc
runtime = ROOT.parents[2] / ".runtime-forza" / "kernels"
kernel = runtime / "python3"
kernel.mkdir(parents=True, exist_ok=True)
(kernel / "kernel.json").write_text(
    json.dumps(
        {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Forza project Python",
            "language": "python",
        }
    ),
    encoding="utf-8",
)
manager = KernelManager(
    kernel_name="python3",
    kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(runtime)]),
)
path = ROOT / args.notebook
assert (
    path.resolve().parent == ROOT
), "Notebook must be inside the project directory"
nb = nbformat.read(path, as_version=4)
client = NotebookClient(
    nb,
    km=manager,
    timeout=3600,
    startup_timeout=120,
    resources={"metadata": {"path": str(ROOT)}},
    on_cell_executed=lambda **kwargs: nbformat.write(nb, path),
)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
    figures = ROOT / "outputs_final/figures"
    figures.mkdir(parents=True, exist_ok=True)
    count = 0
    for cell in nb.cells:
        for item in cell.get("outputs", []):
            if "image/png" in item.get("data", {}):
                count += 1
                (figures / f"figure_{count}.png").write_bytes(
                    base64.b64decode(item["data"]["image/png"])
                )
    print(
        "Saved notebook:",
        path,
        "figures:",
        count,
        flush=True,
    )
