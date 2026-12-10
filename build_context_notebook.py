"""Build the notebook with actual executable training implementations embedded."""

from pathlib import Path
import copy
import subprocess
import sys
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
source = (
    (ROOT / "train_context.py")
    .read_text(encoding="utf-8")
    .split("\ndef main():")[0]
)
source = source.replace(
    "ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()"
)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    md("""# Analisis Sentimen Ulasan Forza Horizon 6 di Steam

Dataset hasil pengambilan sendiri menggunakan Python, bahasa Inggris, tiga kelas: **negatif, netral, positif**. Implementasi ini mencakup ekstraksi fitur, minimal tiga skema pelatihan termasuk deep learning, evaluasi, dan inference. Satu skema tambahan dijalankan bila batas waktu memungkinkan.

**Batas interpretasi:** label utama dibuat oleh model bahasa lokal dan belum disahkan manusia. Angka testing mengukur kesesuaian terhadap label otomatis tersebut, bukan akurasi sentimen menurut manusia. Ringkasan “Mixed” di Steam tidak dipakai sebagai kelas netral.
"""),
    md("""## 1. Sumber dan pengumpulan data mandiri

Sumber: [Forza Horizon 6 di Steam](https://store.steampowered.com/app/2483190/Forza_Horizon_6/), app ID 2483190. `scraping.py` mengambil ulasan langsung dengan Python requests melalui [API ulasan publik Steam](https://partner.steamgames.com/doc/webapi/IUserReviewsService), tanpa login/key. Pengambilan memakai bahasa English, urutan terbaru, semua jenis pembelian, dengan checkpoint dan penghentian pada HTTP 429. Dataset siap pakai dari sumber lain tidak digunakan.

Sampel terbaru berbahasa Inggris ini bukan sampel acak seluruh pemain. Urutan waktu dan filter pembelian memengaruhi distribusinya. Rekomendasi Steam hanya digunakan untuk perbandingan, bukan input model.
"""),
    code("""from pathlib import Path
import json, os, time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=Path.cwd()
pd.set_option('display.max_colwidth',160)
scrape=json.loads((ROOT/'data/scraping_report.json').read_text())
preparation=json.loads((ROOT/'data/data_report.json').read_text())
display(pd.Series({k:v for k,v in scrape.items() if k!='query_summary'},name='pengumpulan'))
display(pd.Series(preparation,name='pembersihan'))
raw=pd.read_csv(ROOT/'data/reviews_raw.csv')
dates=pd.to_datetime(raw.timestamp_created,unit='s',utc=True)
print('Rentang tanggal ulasan (UTC):',dates.min(),'-',dates.max())"""),
    md("""## 2. Pembersihan dan label konteks

`prepare_data.py` menormalisasi Unicode, format BBCode tertentu, URL, dan whitespace; membuang teks kosong/terlalu sedikit huruf serta duplikat ID/teks normalisasi. Negasi dan emoji dipertahankan. Setelah pelabelan, `finalize_context_data.py` memisahkan teks yang jelas didominasi aksara non-Latin (>30 huruf dan lebih dari separuh hurufnya beraksara non-Latin), sebelum pembagian data siswa. Seni teks dan pengulangan huruf hanya ditandai; opini Inggris yang jelas tetap dipertahankan. Pemeriksaan ini tidak memakai hasil akurasi atau skor teacher sebagai alasan eksklusi. Metadata Steam dan pemeriksaan aksara belum merupakan verifikasi bahasa menyeluruh, khususnya bahasa non-Inggris beraksara Latin.

VADER sebelumnya salah membaca beberapa keluhan teknis sebagai netral. Metode utama kini menggunakan [CardiffNLP Twitter-RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), model sentimen Inggris tiga kelas dengan revisi bobot tetap. Model dijalankan lokal, bukan layanan pengiriman ulasan ke luar. Bobot pretrained dipakai sebagai pelabel; dataset proyek tetap berasal dari scraping sendiri.

Ulasan dipecah menjadi jendela 256 token dengan overlap 32 token; maksimal empat jendela dipilih merata. Probabilitas jendela digabung dengan rata-rata berbobot jumlah token. Jika teks lebih panjang, cakupan parsial dicatat. Konflik positif/negatif antarpotongan, margin kecil, dan confidence rendah ditandai untuk audit; **tidak dibuang untuk menaikkan akurasi**. Label adalah argmax negatif/netral/positif; campuran tidak otomatis dijadikan netral.

Model pelabel dilatih pada media sosial, jadi penerapannya pada ulasan game memiliki perbedaan domain. Keyakinan tinggi bukan jaminan label benar. Rekomendasi pemain, skor teacher, dan confidence tidak dipakai sebagai fitur siswa.
"""),
    code(
        """df=pd.read_csv(ROOT/'dataset_context.csv',dtype={'recommendationid':str})
labeling=json.loads((ROOT/'outputs_context/labeling_status.json').read_text())
display(pd.Series(labeling,name='pelabelan'))
display(pd.read_csv(ROOT/'outputs_context/teacher_smoke.csv')[['text','label','confidence']])
display(df[['clean_text','label_native','label_vader','label','confidence','needs_review']].head(8))
assert df.recommendationid.is_unique and df.dedup_key.is_unique
assert set(df.label)=={'negatif','netral','positif'}"""
    ),
    code(
        """labels=['negatif','netral','positif']
fig,axes=plt.subplots(1,2,figsize=(11,3.8))
df.label.value_counts().reindex(labels,fill_value=0).plot.bar(ax=axes[0],color=['#cb5555','#8995a5','#3f9e79'])
axes[0].set(title='Label konteks sementara',ylabel='Ulasan',xlabel='Kelas')
pd.crosstab(df.label_native,df.label).reindex(columns=labels).plot.bar(stacked=True,ax=axes[1],color=['#cb5555','#8995a5','#3f9e79'])
axes[1].set(title='Rekomendasi Steam vs polaritas teks',ylabel='Ulasan',xlabel='Rekomendasi pemain')
plt.tight_layout();plt.show()
display(pd.crosstab(df.label_vader,df.label).reindex(index=labels,columns=labels,fill_value=0))"""
    ),
    md("""## 3. Pemeriksaan diagnostik label

Asisten menilai 60 ulasan pendek acak (15–350 karakter, seed 20261101) tanpa melihat output model per ulasan terlebih dahulu. Enam kasus dicatat ambigu/campuran dan tidak dipaksakan menjadi netral. Penilaian ini merupakan diagnostik asisten, **bukan ground truth manusia**, serta tidak mewakili ulasan panjang. Tidak ada label training yang diubah berdasarkan pemeriksaan ini.

Perbandingan di bawah hanya menunjukkan kesesuaian pelabel terhadap diagnostik tersebut. Kasus ambigu tetap disimpan dan dilaporkan terpisah. Kolom audit manusia tetap belum diisi; `outputs_context/audit_sample.csv` menyediakan sampel tiap kelas untuk ditinjau pengguna.
"""),
    code(
        """diagnostic=pd.read_csv(ROOT/'outputs_context/assistant_diagnostic_60.csv',dtype={'recommendationid':str})
comparison=diagnostic.merge(df[['recommendationid','label','label_vader','confidence']],on='recommendationid',validate='one_to_one')
clear=comparison[comparison.assistant_review_label.isin(labels)]
agreement=pd.Series({'contoh_diagnostik':len(comparison),'contoh_tidak_ambigu':len(clear),
                     'kesesuaian_VADER':clear.label_vader.eq(clear.assistant_review_label).mean(),
                     'kesesuaian_RoBERTa':clear.label.eq(clear.assistant_review_label).mean()})
display(agreement)
display(comparison.loc[comparison.label.ne(comparison.assistant_review_label),['clean_text','assistant_review_label','label','confidence','review_note']].head(15))
comparison.to_csv(ROOT/'outputs_context/diagnostic_comparison.csv',index=False)
agreement.to_json(ROOT/'outputs_context/diagnostic_agreement.json',indent=2)"""
    ),
    md("""## 4. Implementasi skema pelatihan

1. **Linear SVM + TF-IDF kata** unigram/bigram.
2. **Logistic Regression + gabungan TF-IDF kata dan karakter** (3–5 gram).
3. **TextCNN**: embedding 128 dimensi yang dipelajari dari training, tiga cabang convolution (kernel 3, 4, 5; masing-masing 96 filter), max-pooling, dense 128 dan 64, lalu tiga kelas. Dropout, AdamW, bobot kelas, dan early stopping berdasarkan validation macro F1 digunakan.
4. **DistilBERT fine-tuning (tambahan jika waktu cukup)**: model bahasa dasar [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased), head klasifikasi baru, WordPiece maksimal 192 token (head/tail untuk teks panjang), AdamW 2e-5, batch 16, maksimal dua epoch. Dua blok transformer terakhir dan head dilatih; lapisan awal dibekukan untuk menyesuaikan kapasitas GPU dan batas waktu, bukan berdasarkan skor test. Checkpoint dipilih dari validation macro F1. Ini berbeda dari model RoBERTa yang menghasilkan label; bukan penggunaan ulang teacher sebagai model evaluasi.

Algoritma dan metode fitur berbeda; semua memakai pembagian yang sama: 70% training, 10% validation, 20% testing, stratified, seed 42. Kosakata/TF-IDF hanya dipelajari dari training. Teks identik yang dinormalisasi tidak melintasi subset. C dan pembobotan kelas dibandingkan pada validation (SVM: C 0,5/1/2; Logistic Regression: C 1/4; masing-masing balanced/tanpa bobot). Pilihan memakai validation macro F1, dengan accuracy sebagai pemecah seri. Test tidak dipakai memilih parameter atau epoch; model inference juga dipilih dari validation. Model pelabel RoBERTa bukan model siswa yang diuji.

Kode berikut sama dengan `train_context.py` dan disertakan penuh agar prosedur fit dan arsitektur dapat diperiksa di notebook.
"""),
    code(source),
    code(
        """OUT.mkdir(exist_ok=True)
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
_,parts=load_splits()
display(pd.DataFrame([{'subset':name,'samples':len(frame),**frame.label.value_counts().to_dict()} for name,frame in parts.items()]))
print('Perangkat deep learning:','GPU '+torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
stop_at=os.environ.get('FORZA_STOP_AT_UTC')
deadline=datetime.fromisoformat(stop_at).timestamp() if stop_at else time.time()+3600
print('Batas runtime proses ini (WIB):',pd.Timestamp(deadline,unit='s',tz='UTC').tz_convert('Asia/Jakarta'))"""
    ),
    code("""# Pelatihan benar-benar dijalankan; hasil disimpan bertahap.
train(parts,deadline)"""),
    md("""## 5. Evaluasi hasil aktual

Testing dilakukan setelah konfigurasi model ditetapkan dan epoch CNN dipilih dari validation. Akurasi terhadap weak labels tidak membuktikan akurasi terhadap penilaian manusia. Macro F1 dan metrik per kelas disertakan agar kelas minoritas tidak tertutup akurasi mayoritas.
"""),
    code(
        """evaluate(parts)
summary=pd.read_csv(OUT/'experiment_summary.csv')
status=json.loads((OUT/'status.json').read_text())
metrics=json.loads((OUT/'metrics.json').read_text())
display(summary.round(4))
print('Baseline kelas mayoritas pada test:',status['majority_baseline_test_accuracy'])
print('Dipilih dari validation macro F1:',status['selected_by_validation_macro_f1'])"""
    ),
    code(
        """from sklearn.metrics import ConfusionMatrixDisplay
fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics),4))
for ax,(name,scores) in zip(np.atleast_1d(axes),metrics.items()):
    ConfusionMatrixDisplay(np.array(scores['test']['confusion_matrix']),display_labels=CLASSES).plot(ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
plt.tight_layout();plt.show()
for name,scores in metrics.items():
    print(name)
    display(pd.DataFrame(scores['test']['classification_report']).T.round(4))"""
    ),
    code("""history=pd.read_json(OUT/'cnn_history.json')
display(history)
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
history.plot(x='epoch',y='train_loss',ax=axes[0],legend=False)
axes[0].set(title='Loss training TextCNN',ylabel='Cross entropy')
history.plot(x='epoch',y=['validation_accuracy','validation_macro_f1'],ax=axes[1])
axes[1].set(title='Validation TextCNN',ylabel='Skor')
plt.tight_layout();plt.show()"""),
    code("""if (OUT/'distilbert_history.json').exists():
    bert_history=pd.read_json(OUT/'distilbert_history.json')
    print('Epoch DistilBERT yang selesai:')
    display(bert_history)
    bert_history.plot(x='epoch',y=['validation_accuracy','validation_macro_f1'],marker='o',figsize=(6,3))
    plt.title('Validation DistilBERT');plt.ylabel('Skor');plt.tight_layout();plt.show()
else:
    print('Tidak ada epoch DistilBERT selesai; lihat log batas waktu.')"""),
    md("""## 6. Inference kategorikal

Kalimat berikut adalah contoh buatan untuk demonstrasi; tidak ditambahkan ke dataset. Prediksi yang salah tetap ditampilkan. Model dipilih berdasarkan validation, bukan berdasarkan keberhasilan pada contoh-contoh ini.
"""),
    code("""display(pd.read_csv(OUT/'inference.csv'))"""),
    md("""## 7. Kriteria dan keterbatasan

Tabel ini menunjukkan hasil terukur, bukan janji nilai reviewer. Data dan label tetap perlu ditinjau pengguna sebelum submission. Label negatif/netral/positif berasal dari polaritas teks; rekomendasi Steam tidak digunakan untuk menciptakan kelas netral.

Keterbatasan: label otomatis/domain media sosial, cakupan parsial pada teks sangat panjang, bahasa berdasarkan metadata Steam, sampel ulasan terbaru, slang/sarkasme, serta tidak adanya audit manusia yang disahkan. Akurasi tinggi pada label teacher dapat mencerminkan peniruan teacher. Penggunaan model pretrained harus dijelaskan dan sumbernya dicantumkan; dataset proyek sendiri merupakan hasil pengambilan Python langsung.
"""),
    code(
        """criteria={'minimal_3000_data_bersih':len(df)>=3000,'minimal_10000_data_bersih':len(df)>=10000,
          'tiga_kelas':set(df.label)==set(CLASSES),'minimal_tiga_skema':status['schemes']>=3,
          'deep_learning_dilatih':(OUT/'TextCNN_best.pt').exists(),
          'minimal_satu_testing_85':status['at_least_one_test_at_least_85'],
          'minimal_tiga_testing_85':status['at_least_three_test_at_least_85'],
          'satu_training_testing_di_atas_92':status['one_train_and_test_above_92'],
          'inference_kategorikal':True,'audit_manusia_selesai':False}
display(pd.Series(criteria,name='hasil_aktual'))
display(pd.Series(status,name='status_eksperimen'))"""
    ),
]
additional_builder = ROOT / "build_additional_notebook.py"
if additional_builder.exists():
    subprocess.run([sys.executable, str(additional_builder)], check=True)
    extra = nbf.read(ROOT / "ablation_svm_word_char.ipynb", as_version=4)
    cut = next(
        i
        for i, c in enumerate(nb.cells)
        if c.cell_type == "markdown" and c.source.startswith("## 5.")
    )
    extra_cells = copy.deepcopy(extra.cells)
    for c in extra_cells:
        if c.cell_type == "code":
            c.outputs = []
            c.execution_count = None
    nb.cells = nb.cells[:cut] + extra_cells
    nb.cells[0].source = nb.cells[0].source.replace(
        "Satu skema tambahan dijalankan bila batas waktu memungkinkan.",
        "Skema tambahan mencakup DistilBERT (bila waktu cukup) dan ablasi SVM kata/karakter yang diputuskan dari validation sebelum testing.",
    )
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.12"},
}
nbf.write(nb, ROOT / "pelatihan_forza_tiga_kelas.ipynb")
print("Created", ROOT / "pelatihan_forza_tiga_kelas.ipynb")
