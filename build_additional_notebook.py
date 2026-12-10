"""Executable feature-ablation continuation; its plan predates test evaluation."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
source = (
    (ROOT / "train_additional_svm.py")
    .read_text(encoding="utf-8")
    .split('\nif __name__=="__main__":')[0]
)
source = source.replace(
    "ROOT=Path(__file__).resolve().parent", "ROOT=Path.cwd()"
)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
    md("""## 5. Ablasi fitur tambahan: SVM kata + karakter

Percobaan ini didaftarkan **sebelum hasil testing tersedia**, karena validation menunjukkan fitur gabungan lebih baik daripada fitur kata saja. Algoritma SVM dipertahankan agar pengaruh ekstraksi fitur dapat diperiksa. Rencana dan waktu pendaftaran ada di `outputs_final/additional_svm_plan.json`.

Transformasi kata/karakter yang dipakai sudah di-fit pada training oleh skema Logistic Regression. SVM baru dilatih pada training; C dan bobot kelas dipilih dari validation macro F1 (accuracy sebagai pemecah seri). Tidak ada parameter yang dipilih dari skor testing. Ini eksperimen tambahan, bukan penggandaan hasil model yang sama.
"""),
    code(
        """from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display
import train_context as tc
ROOT=Path.cwd()
OUT=ROOT/'outputs_final'
CLASSES=['negatif','netral','positif']
torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
if (OUT/'additional_svm_plan.json').exists():
    display(pd.Series(json.loads((OUT/'additional_svm_plan.json').read_text()),name='rencana_sebelum_test'))
else:
    print('Rencana akan didaftarkan pada sel fit berikut sebelum testing.')"""
    ),
    code(source),
    code(
        """# Fit tambahan benar-benar dijalankan; seluruh pilihan hanya dari validation.
additional_model,parts=fit_additional()
display(pd.read_csv(OUT/'additional_svm_validation_search.csv'))"""
    ),
    md("""## 6. Evaluasi final semua skema

Prediksi seluruh model memakai baris dan split yang sama. Prediksi model dasar yang sudah diverifikasi dapat digunakan kembali apabila bobot, split, label, cakupan, dan metriknya cocok; provenance hash disimpan. Skema baru tetap dihitung dari model yang dilatih. Ini menghindari pengulangan inferensi transformer tanpa mengganti angka hasilnya. Eksekusi baru yang melatih ulang bobot akan menghitung ulang prediksi yang diperlukan. Fitur siswa hanya teks. Akurasi menunjukkan kesesuaian dengan label konteks otomatis; itu bukan akurasi yang sudah divalidasi manusia. Model inference dipilih dari validation, bukan testing.
"""),
    code(
        """from evaluate_additional import evaluate_additional
evaluate_additional(additional_model,parts)
summary=pd.read_csv(OUT/'experiment_summary.csv')
metrics=json.loads((OUT/'metrics.json').read_text())
status=json.loads((OUT/'status.json').read_text())
display(pd.Series(json.loads((OUT/'reuse_provenance.json').read_text()),name='provenance_prediksi_dasar'))
display(summary.round(4))
print('Baseline kelas mayoritas pada test:',status['majority_baseline_test_accuracy'])
print('Model dipilih dari validation macro F1:',status['selected_by_validation_macro_f1'])"""
    ),
    code(
        """from sklearn.metrics import ConfusionMatrixDisplay
import math
columns=min(3,len(metrics));rows=math.ceil(len(metrics)/columns)
fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4*rows))
for ax,(name,scores) in zip(np.atleast_1d(axes).ravel(),metrics.items()):
    ConfusionMatrixDisplay(np.array(scores['test']['confusion_matrix']),display_labels=CLASSES).plot(ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
for ax in np.atleast_1d(axes).ravel()[len(metrics):]:ax.set_visible(False)
plt.tight_layout();plt.show()
for name,scores in metrics.items():
    print(name)
    display(pd.DataFrame(scores['test']['classification_report']).T.round(4))"""
    ),
    code(
        """history=pd.read_json(OUT/'cnn_history.json')
display(history)
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
history.plot(x='epoch',y='train_loss',ax=axes[0],legend=False)
axes[0].set(title='Loss training TextCNN',ylabel='Cross entropy')
history.plot(x='epoch',y=['validation_accuracy','validation_macro_f1'],ax=axes[1])
axes[1].set(title='Validation TextCNN',ylabel='Skor')
plt.tight_layout();plt.show()
if (OUT/'distilbert_history.json').exists():
    bert_history=pd.read_json(OUT/'distilbert_history.json')
    display(bert_history)
    bert_history.plot(x='epoch',y=['validation_accuracy','validation_macro_f1'],marker='o',figsize=(6,3))
    plt.title('Validation DistilBERT');plt.ylabel('Skor');plt.tight_layout();plt.show()"""
    ),
    md("""## 7. Inference kategorikal

Contoh buatan berikut tidak dimasukkan ke dataset. Output berasal dari model siswa yang dipilih dari validation. Kesalahan prediksi tetap ditampilkan.
"""),
    code("""display(pd.read_csv(OUT/'inference.csv'))"""),
    md("""## 8. Kriteria dan batas interpretasi

Tabel ini memuat hasil terukur, bukan jaminan nilai reviewer. Label konteks tetap merupakan weak labels dari model media sosial yang diterapkan pada ulasan game. Audit manusia belum selesai; confidence tinggi tidak menjamin label benar. Data memakai sampel ulasan terbaru, pemeriksaan bahasa terbatas, dan sebagian teks panjang hanya tercakup sebagian. Kasus campuran/sarkastik, termasuk keluhan yang diawali pujian, tetap membutuhkan pemeriksaan.

Minimal tiga dari lima skema dapat digunakan untuk menilai saran eksperimen; tidak semua skema harus dianggap berhasil. Lihat angka aktual per skema. Model pelabel dan model siswa berbeda; skor teacher atau rekomendasi Steam tidak dipakai sebagai fitur siswa.
"""),
    code("""data=pd.read_csv(ROOT/'dataset_context.csv')
criteria={'minimal_3000_data_bersih':len(data)>=3000,'minimal_10000_data_bersih':len(data)>=10000,
          'tiga_kelas':set(data.label)==set(CLASSES),'minimal_tiga_skema':status['schemes']>=3,
          'deep_learning_dilatih':(OUT/'TextCNN_best.pt').exists(),
          'minimal_satu_testing_85':status['at_least_one_test_at_least_85'],
          'minimal_tiga_testing_85':status['at_least_three_test_at_least_85'],
          'satu_training_testing_di_atas_92':status['one_train_and_test_above_92'],
          'inference_kategorikal':True,'audit_manusia_selesai':False}
display(pd.Series(criteria,name='hasil_aktual'))
display(pd.Series(status,name='status_eksperimen'))"""),
]
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.12"},
}
nbf.write(nb, ROOT / "ablation_svm_word_char.ipynb")
print("Created additional notebook")
