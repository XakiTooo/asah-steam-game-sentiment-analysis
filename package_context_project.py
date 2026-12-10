"""Save measured progress and a compact review/submission-candidate archive."""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_final"


def main():
    status = json.loads((OUT / "status.json").read_text())
    label = json.loads(
        (ROOT / "outputs_context/labeling_status.json").read_text()
    )
    raw = json.loads((ROOT / "data/scraping_report.json").read_text())
    checks = json.loads((OUT / "verification.json").read_text())
    summary = pd.read_csv(OUT / "experiment_summary.csv")
    now = datetime.now(timezone(timedelta(hours=7))).strftime(
        "%d %B %Y %H:%M:%S WIB"
    )
    complete_targets = (
        status["samples"] >= 3000 and status["at_least_one_test_at_least_85"]
    )
    headline = (
        "Ambang utama eksperimen tercapai terhadap label otomatis; perlu ditinjau pengguna."
        if complete_targets
        else "Progres belum memenuhi semua ambang utama submission."
    )
    table = "| Skema | Training | Validation | Testing | Test macro F1 |\n|---|---:|---:|---:|---:|\n"
    for row in summary.itertuples():
        table += f"| {row.scheme} | {row.train_accuracy*100:.2f}% | {row.validation_accuracy*100:.2f}% | {row.test_accuracy*100:.2f}% | {row.test_macro_f1*100:.2f}% |\n"
    text = f"""# Analisis Sentimen Forza Horizon 6 di Steam

Disimpan: {now}

**{headline}** Notebook utama adalah `pelatihan_forza_tiga_kelas.ipynb`, dataset pelatihan adalah `dataset_context.csv`. Dataset `dataset.csv` mempertahankan rekomendasi Steam dua kelas untuk referensi dan reproduksi preprocessing.

## Data dan label

- Pengambilan Python langsung: **{raw['collected_reviews']:,} ulasan**, bahasa English, urutan terbaru, semua jenis pembelian.
- Dataset akhir yang dianalisis: **{status['samples']:,} ulasan unik**, setelah pembersihan dan pemisahan {label.get('excluded_obvious_non_english_script',0)} teks yang jelas didominasi aksara non-Latin.
- Label konteks sementara: **{label['label_counts']}**.
- Sumber: [Forza Horizon 6, app 2483190](https://store.steampowered.com/app/2483190/Forza_Horizon_6/).
- API publik resmi: [IUserReviewsService](https://partner.steamgames.com/doc/webapi/IUserReviewsService). `scraping.py` menggunakan requests tanpa login atau API key, menyimpan cursor/checkpoint, dan berhenti saat HTTP 429. Bukan dataset siap pakai.

**Label bukan ground truth manusia.** Model [CardiffNLP Twitter-RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) berjalan lokal sebagai pelabel, dengan revisi tetap `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` (CC BY 4.0). Probabilitas beberapa jendela teks digabung, argmax menentukan negatif/netral/positif. “Mixed” pada ringkasan Steam tidak dipakai sebagai kelas netral. Konflik potongan, confidence rendah, dan cakupan parsial ditandai untuk audit, tidak dibuang demi akurasi.

Sebanyak {label['flagged_for_review']:,} ulasan ditandai untuk ditinjau; {label['partial_text_coverage']:,} memiliki cakupan parsial karena sangat panjang. Bahasa mengikuti metadata Steam dan pemeriksaan aksara, sehingga bahasa non-Inggris beraksara Latin tetap memerlukan audit. Sampel merupakan ulasan terbaru, bukan sampel acak semua pemain.

`outputs_context/assistant_diagnostic_60.csv` menyimpan penilaian awal asisten pada 60 ulasan pendek acak, sebelum melihat keluaran model per ulasan. Enam kasus ambigu dipisahkan, bukan dipaksakan netral. Ini diagnostik asisten, bukan anotasi manusia atau test set representatif. Label training tidak diubah berdasarkan diagnostik. `outputs_context/audit_sample.csv` menyediakan sampel tiap kelas untuk pemeriksaan pengguna.

## Hasil aktual

{table}

Baseline kelas mayoritas pada test: **{status['majority_baseline_test_accuracy']*100:.2f}%**. Model inference dipilih dari validation macro F1: **{status['selected_by_validation_macro_f1']}**. Angka testing mengukur kesesuaian terhadap label pelabel pretrained, bukan akurasi sentimen terhadap penilaian manusia. Tidak ada jaminan nilai reviewer.

- Jumlah skema selesai: {status['schemes']}.
- Minimal satu testing ≥85%: {status['at_least_one_test_at_least_85']}.
- Minimal tiga testing ≥85%: {status['at_least_three_test_at_least_85']}.
- Minimal satu training dan testing >92%: {status['one_train_and_test_above_92']}.
- Pemeriksaan integritas data, split, prediksi, dan notebook: {checks['all_integrity_checks_pass']}.

## Metode dan pencegahan kebocoran

Tiga skema utama: Linear SVM + TF-IDF kata; Logistic Regression + TF-IDF kata/karakter; TextCNN + embedding yang dipelajari dari training. Skema tambahan bila waktu cukup adalah fine-tuning dua blok akhir dan head baru [DistilBERT dasar](https://huggingface.co/distilbert/distilbert-base-uncased), revisi `12040accade4e8a0f71eabdb258fecc2e7e948be` (Apache 2.0). Model siswa berbeda dari model pelabel. Ablasi SVM dengan fitur gabungan kata/karakter juga didaftarkan berdasarkan validation sebelum testing; rencana dan pilihan parameter ada pada `outputs_final/additional_svm_plan.json` dan `additional_svm_validation_search.csv`.

Split stratified 70/10/20 dengan seed 42, ID dan teks normalisasi unik lintas subset. Fitur/kosakata dipelajari dari training. **Hanya teks** yang menjadi input; rekomendasi Steam, ID, label, skor teacher, confidence, dan metadata lain tidak menjadi fitur. Pemilihan C/bobot kelas serta epoch memakai validation, bukan testing. Lihat `outputs_final/validation_search.csv`, riwayat epoch, manifest split, dan prediksi untuk memeriksa angka.

## Berkas utama

- `pelatihan_forza_tiga_kelas.ipynb`: seluruh implementasi dan proses fit dijalankan dengan output, grafik, evaluasi, dan inference kategorikal.
- `scraping.py`, `prepare_data.py`, `label_context.py`, `finalize_context_data.py`: pengambilan dan persiapan data.
- `dataset_context.csv`: dataset tiga kelas utama. `dataset.csv`: referensi rekomendasi dua kelas.
- `train_context.py`: sumber implementasi yang juga ditanamkan ke notebook.
- `train_additional_svm.py`: ablasi ekstraksi fitur yang dilatih hanya pada training dan dipilih dari validation.
- `inference.py`: prediksi kelas dari model yang dipilih validation.
- `requirements.txt`, `requirements-lock.txt`: pustaka dan versi lingkungan yang digunakan.
- `PENJELASAN_PROYEK.md`: penjelasan tujuan, label, training/validation/testing, dan cara membaca hasil.
- `outputs_final/metrics.json`, `experiment_summary.csv`, `predictions.csv`, `verification.json`: hasil yang diukur, bukan angka target.

## Menjalankan ulang

Gunakan Python 3.12 dan lingkungan terpisah. Pasang `requirements.txt`. Untuk GPU yang digunakan pada eksperimen ini, pasang PyTorch 2.6 dari index CUDA 12.4 resmi sebelum requirements: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`. CPU juga dapat dipakai, dengan waktu lebih lama.

Urutan lengkap: `python scraping.py --target 15000`, `python prepare_data.py`, `python download_teacher.py`, `python label_context.py`, `python finalize_context_data.py`, `python download_student.py`, `python build_context_notebook.py`, lalu `python execute_context_notebook.py`. Pelabelan/pelatihan CLI mempunyai batas default satu jam; batas waktu dapat diberikan memakai `--stop-at-utc`. Jika dataset berubah, arsipkan folder hasil eksperimen lama sebelum membuat split baru; jangan memilih ulang split hanya untuk mendapatkan skor lebih tinggi.

Skrip download hanya mengambil bobot publik dan tidak mengirim ulasan. Cache bobot berada di luar folder proyek. Bobot DistilBERT yang besar tidak dimasukkan ke ZIP ringkas; untuk menjalankan ulang inference DistilBERT dari ZIP, jalankan pelatihan untuk membuatnya kembali. Output inference sudah ada di notebook. File lokal asli tetap mempertahankan bobot hasil pelatihan. Bobot SVM/LogReg/TextCNN yang lebih kecil ikut dikemas. Notebook final dapat menyusun sel pelatihan dan sel lanjutan yang benar-benar dieksekusi dalam dua kernel lokal; output/count asli dipertahankan, bukan dibuat-buat. `outputs_final/notebook_provenance.json` mencatat asalnya bila komposisi inkremental digunakan. Eksekusi ulang berurutan dari awal menjalankan pelatihan dasar, ablasi, lalu evaluasi final pada urutan yang sama.

## Sebelum dikumpulkan

Tinjau notebook dan pahami alur scraping, pelabelan, serta batas interpretasi akurasi. Audit label, terutama netral, sarkasme, ulasan campuran, dan teks panjang. Tidak ada klaim audit manusia selesai. Gunakan hasil dan batasan aktual untuk menilai kesesuaian kriteria Dicoding; jangan mengganti angka testing atau label sulit demi terlihat lulus.
"""
    history = ROOT / "README_pilot_history.md"
    if not history.exists() and (ROOT / "README.md").exists():
        history.write_text(
            (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8"
        )
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    progress = f"# Progres per {now}\n\n{headline}\n\nData akhir: {status['samples']:,} sampel tiga kelas.\n\n{table}\n\nDetail prosedur, audit, dan keterbatasan ada di README. Notebook dijalankan dan pemeriksaan integritas lulus: {checks['all_integrity_checks_pass']}. Label belum disahkan manusia. Batas kerja yang diminta pengguna: 09.00 WIB pada 1 November 2026.\n"
    (ROOT / "PROGRES.md").write_text(progress, encoding="utf-8")
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    (ROOT / "requirements-lock.txt").write_text(
        frozen.stdout, encoding="utf-8"
    )
    suffix = "" if complete_targets else "_PROGRES"
    archive = (
        ROOT.parent
        / f"Forza_Horizon_6_Analisis_Sentimen_2026-11-01{suffix}.zip"
    )
    temporary_archive = archive.with_suffix(".zip.tmp")
    scripts = {
        "scraping.py",
        "prepare_data.py",
        "download_teacher.py",
        "download_student.py",
        "label_context.py",
        "finalize_context_data.py",
        "train_context.py",
        "build_context_notebook.py",
        "execute_context_notebook.py",
        "inference.py",
        "verify_context_project.py",
        "package_context_project.py",
        "train_additional_svm.py",
        "build_additional_notebook.py",
        "compose_context_notebook.py",
        "evaluate_additional.py",
    }
    root_files = scripts | {
        "README.md",
        "PROGRES.md",
        "PENJELASAN_PROYEK.md",
        "requirements.txt",
        "requirements-lock.txt",
        "dataset.csv",
        "dataset_context.csv",
        "pelatihan_forza_tiga_kelas.ipynb",
    }
    included = []
    with ZipFile(
        temporary_archive,
        "w",
        compression=ZIP_DEFLATED,
        compresslevel=6,
    ) as z:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if "__pycache__" in rel.parts or path.suffix == ".log":
                continue
            take = len(rel.parts) == 1 and path.name in root_files
            if rel.parts[0] == "data" and not path.name.endswith(
                "_model_path.txt"
            ):
                take = True
            if rel.parts[0] == "outputs_context":
                take = True
            if rel.parts[0] == "outputs_final":
                take = (
                    "DistilBERT_best" not in rel.parts
                    or path.name == "training_selection.json"
                )
            if take:
                z.write(path, Path(ROOT.name) / rel)
                included.append(str(rel))
    with ZipFile(temporary_archive) as z:
        assert z.testzip() is None
        for name in [
            "scraping.py",
            "requirements.txt",
            "dataset_context.csv",
            "pelatihan_forza_tiga_kelas.ipynb",
        ]:
            assert any(n.endswith("/" + name) for n in z.namelist()), name
    temporary_archive.replace(archive)
    manifest = {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": included,
    }
    (OUT / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ["archive", "bytes", "sha256"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
