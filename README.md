# Asah — Steam Game Sentiment Analysis

Proyek analisis sentimen ulasan berbahasa Inggris dari Steam untuk program Asah. Model memprediksi **negatif, netral, atau positif** dari teks ulasan. Penulis: **Dzaki Ghatfaan Abhipraya**.

## Tujuan dan sumber data

Memetakan opini pemain sebagai bahan eksplorasi bagi pengembang/publisher. Nama yang dicatat proyek adalah **Forza Horizon 6**, Steam App ID **2483190**: [halaman sumber](https://store.steampowered.com/app/2483190/Forza_Horizon_6/). Identitas ini mengikuti metadata pengambilan lokal, bukan verifikasi katalog terkini.

`scraping.py` mengambil 15.000 ulasan melalui endpoint publik Steam pada **1 November 2026, 00:27–00:31 UTC**. Data akhir berisi **11.785** ulasan setelah pembersihan, deduplikasi, dan penyaringan aksara. Lihat `data/scraping_report.json`, laporan persiapan, dan notebook untuk rincian pengurangan data; selisih jumlah bukan penambahan data sintetis.

Label dibuat dengan **cardiffnlp/twitter-roberta-base-sentiment-latest**: 6.186 positif, 3.762 negatif, dan 1.837 netral. Label merupakan prediksi model pretrained, **bukan ground truth anotator manusia**. Status agregat Steam “Mixed” tidak digunakan sebagai label netral.

## Alur proyek

1. Mengambil ulasan dan menyimpan hasil mentah.
2. Membersihkan teks, menangani duplikat, dan memberi label otomatis.
3. Membagi data secara stratified **70% train / 10% validation / 20% test**, seed 42.
4. Melatih fitur/model pada train dan memilih konfigurasi berdasarkan validation.
5. Mengukur test, membuat grafik, dan melakukan inference kategorikal.

## Hasil tersimpan

Angka berikut berasal dari `outputs_final/experiment_summary.csv`, bukan target rubrik.

| Model | Train accuracy | Validation accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| SVM + word TF-IDF | 97,45% | 83,29% | 81,93% | 78,45% |
| Logistic Regression + word/char TF-IDF | 98,53% | 85,41% | 82,99% | 79,90% |
| TextCNN + embedding | 97,35% | 82,95% | 78,49% | 75,31% |
| DistilBERT fine-tuning | 87,76% | 87,28% | 85,74% | 83,04% |
| SVM + word/char TF-IDF | 98,87% | 85,67% | 83,37% | 80,03% |

DistilBERT dipilih berdasarkan validation macro F1. Testing mengukur kesesuaian terhadap label otomatis RoBERTa. Model SVM, Logistic Regression, dan TextCNN menunjukkan gap train–test besar; proyek tidak mengklaim overfitting telah sepenuhnya terselesaikan. Tiga skema dengan testing ≥85% dan target train/test >92% belum tercapai pada hasil ini.

## Struktur

```text
pelatihan_forza_tiga_kelas.ipynb   # notebook utama beroutput
scraping.py                      # pengambilan data
prepare_data.py                  # preprocessing
label_context.py                # label otomatis
finalize_context_data.py         # dataset final
train_context.py                 # training dan evaluasi
inference.py                     # inference model terpilih
dataset_context.csv              # dataset tiga kelas
data/                            # data mentah dan laporan
outputs_final/                   # metrik, prediksi, dan manifest split
docs/                            # penjelasan tambahan
```

## Menjalankan

Gunakan Python 3.12 dan environment terpisah. Dari root repo:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Buka `pelatihan_forza_tiga_kelas.ipynb`, pilih kernel environment tersebut, lalu jalankan berurutan. Notebook menyertakan implementasi pendukung. Unduhan pretrained model memerlukan internet; GPU mempercepat fine-tuning.

Untuk membangun ulang data, urutannya: `scraping.py`, `prepare_data.py`, `download_teacher.py`, `label_context.py`, `finalize_context_data.py`, dan `download_student.py`. Baca argumen CLI masing-masing sebelum menjalankannya; scraping baru dapat mengubah dataset dan hasil. Gunakan data tersimpan untuk meninjau eksperimen asli.

Bobot model terlatih dan cache tidak dimasukkan ke Git. `inference.py` membutuhkan bobot hasil training di `outputs_final/`; jalankan training terlebih dahulu. Path absolut cache mesin lama harus dibuat ulang lewat skrip download, bukan disalin.

## Keterbatasan dan penggunaan

- Audit label oleh pengguna belum dinyatakan selesai. Diagnostik asisten tidak setara anotasi manusia.
- Metadata English dan penyaringan aksara belum menjamin seluruh teks berbahasa Inggris.
- Ulasan terbaru dapat bias terhadap waktu pengambilan; bukan sampel acak seluruh pemain.
- Sarkasme, negasi, slang, dan ulasan campuran masih memerlukan analisis kesalahan mendalam.
- Notebook hasil inkremental menyimpan provenance; output yang ada tidak berarti seluruh cell dieksekusi dalam satu kernel baru.

Data ulasan adalah konten pihak ketiga. Repositori ini tidak memberikan lisensi baru atas ulasan, merek game, atau checkpoint pretrained. Ikuti ketentuan Steam dan lisensi masing-masing model.

## Proses pengerjaan dan pelajaran

Proyek dimulai dengan menentukan sumber ulasan Steam, mengambil data sendiri melalui Python, lalu memisahkan rekomendasi biner Steam dari label sentimen tiga kelas berbasis teks. RoBERTa digunakan sebagai pelabel, sementara SVM, Logistic Regression, TextCNN, dan DistilBERT menjadi model yang dibandingkan. Ekstraksi fitur dan kosakata dipelajari dari train; validation dipakai untuk pemilihan konfigurasi.

Eksperimen tambahan word/character TF-IDF dilakukan untuk melihat dampak representasi teks. DistilBERT memberikan hasil test tertinggi pada tabel tersimpan, tetapi beberapa model lain memiliki training accuracy jauh di atas testing. Temuan tersebut dicatat sebagai keterbatasan, bukan dihilangkan dari laporan. Umpan balik reviewer pada proyek sentimen menekankan generalisasi, analisis kesalahan, dan audit pelabelan. Hasil lulus submission tidak berarti semua target tambahan tercapai.

Pengembangan berikutnya adalah audit label oleh manusia pada sampel representatif, pembahasan kesalahan negasi/sarkasme, serta evaluasi pada ulasan dari periode baru. Hindari memilih split atau menghapus label sulit hanya demi menaikkan accuracy.


## Penulis dan kontak

**Dzaki Ghatfaan Abhipraya**  
GitHub: [XakiTooo](https://github.com/XakiTooo)  
Email: [dghatfaan@gmail.com](mailto:dghatfaan@gmail.com)

Repositori ini mendokumentasikan proyek pembelajaran. Angka evaluasi, temuan visual, dan catatan review disajikan sesuai artefak tersimpan; materi pihak ketiga mengikuti ketentuan sumbernya.
