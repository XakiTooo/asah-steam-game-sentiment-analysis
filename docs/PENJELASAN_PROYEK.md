# Memahami proyek analisis sentimen Forza

## Tujuan dan data

Proyek ini mengklasifikasikan **polaritas isi ulasan** Forza Horizon 6 menjadi negatif, netral, dan positif. Data diambil sendiri dengan Python dari endpoint publik Steam, bukan mengunduh dataset buatan orang lain. Pengambilan memilih ulasan berbahasa English menurut metadata Steam, urutan terbaru, dan semua jenis pembelian.

Dataset tidak mewakili semua pemain: hanya orang yang menulis ulasan, dengan bahasa dan rentang waktu yang terambil. Ringkasan “Mixed” di halaman toko adalah agregat rekomendasi banyak pemain; itu bukan label netral untuk satu ulasan.

## Mengapa label teks berbeda dari rekomendasi Steam

Pemain hanya memilih Recommended atau Not Recommended. Sementara itu, isi ulasannya bisa memuji, mengeluh, atau sekadar memberikan informasi. Karena proyek ini ingin tiga kelas, label utama dibuat dari **teks**, sedangkan rekomendasi asli tetap disimpan sebagai referensi.

Positif berarti evaluasi baik yang dominan; negatif berarti keluhan atau evaluasi buruk yang dominan. Netral berarti teks deskriptif atau pertanyaan tanpa penilaian yang jelas. Contoh “Game is in Japan” masuk akal sebagai netral. “FC11 crashes all the time” merupakan keluhan dan seharusnya negatif.

Campuran tidak otomatis berarti netral. “Beautiful graphics, but the constant crashes ruin the experience” berisi pujian sekaligus keluhan, tetapi keluhan akhirnya dominan. Kasus yang tidak jelas ditandai untuk diperiksa, bukan dipaksakan agar jumlah kelas terlihat bagus.

## Cara membuat label konteks

Pelabel VADER yang memakai kamus awalnya melewatkan beberapa keluhan teknis. Metode utama kemudian memakai [model sentimen CardiffNLP RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), yang menghasilkan probabilitas negatif, netral, dan positif. Model dijalankan lokal. Ulasan panjang dibagi menjadi beberapa potongan; hasilnya digabung dan cakupan yang tidak lengkap dicatat.

Ini tetap **label otomatis**, bukan kebenaran yang disahkan manusia. Model berasal dari domain media sosial dan masih bisa salah pada slang, sarkasme, atau pujian bersyarat. Contoh yang tersisa dan sampel tiap kelas disimpan di `outputs_context/audit_sample.csv` serta `priority_label_review.csv`. Pemeriksaan 60 contoh oleh asisten merupakan diagnostik, bukan anotasi manusia atau test set representatif.

## Cara model siswa dilatih

Model pelabel membuat target kelas. Model siswa kemudian belajar memetakan **teks ulasan** ke target itu. Siswa tidak menerima rekomendasi Steam, label, ID, confidence, atau probabilitas pelabel sebagai fitur. Memasukkan target atau turunannya sebagai fitur akan membuat evaluasi menyesatkan.

Training sekitar 70% dipakai untuk mempelajari fitur dan parameter. Validation sekitar 10% dipakai memilih konfigurasi serta epoch. Testing sekitar 20% dipakai untuk mengukur hasil setelah pilihan konfigurasi ditetapkan. ID dan teks duplikat yang telah dinormalisasi tidak melintasi subset.

TF-IDF memberi bobot pada kata atau potongan karakter yang informatif. SVM dan Logistic Regression mempelajari hubungan fitur tersebut dengan kelas. Fitur karakter membantu menangani variasi ejaan. Perbandingan SVM kata saja dan SVM kata/karakter merupakan pemeriksaan pengaruh ekstraksi fitur dengan algoritma yang sama.

TextCNN mempelajari embedding dan pola lokal pada teks. DistilBERT memakai representasi bahasa pretrained dengan head klasifikasi baru; dua blok akhir dan head dilatih untuk menyesuaikan kapasitas laptop. Keduanya berbeda dari RoBERTa yang dipakai sebagai pelabel. Deep learning tidak otomatis lebih baik; bandingkan hasil aktualnya.

## Membaca hasil

Accuracy adalah proporsi prediksi yang cocok dengan label acuan. Macro F1 memberi bobot yang sama pada setiap kelas, sehingga hasil kelas netral atau negatif tidak tertutup oleh kelas positif yang lebih banyak. Confusion matrix menunjukkan kelas mana yang sering tertukar.

Skor training tinggi tetapi validation/testing lebih rendah menunjukkan model terlalu menghafal atau belum bisa melakukan generalisasi. Epoch tidak dipilih dari testing. Model inference dipilih menggunakan validation macro F1; model dengan testing tertinggi belum tentu model yang dipilih.

Karena acuannya label otomatis, skor testing terutama menunjukkan **seberapa baik siswa meniru keputusan pelabel**. Audit manusia tetap berguna untuk menilai apakah label acuan sudah masuk akal. Confidence tinggi pun bisa salah. Lihat `README.md` dan `outputs_final/experiment_summary.csv` untuk angka yang benar-benar diukur; jangan mengganti angka atau memilih ulang split untuk mengejar syarat.

## Inference dan pengumpulan tugas

`inference.py` menerima teks baru dan menghasilkan kelas kategorikal. Contoh output sudah disimpan di notebook. Kalimat contoh tidak ditambahkan ke dataset untuk menaikkan skor.

Berkas utama adalah notebook pelatihan yang sudah dijalankan, kode scraping Python, requirements, serta dataset hasil pengambilan. `README.md` menunjukkan dataset tiga kelas yang dipakai dan cara mereproduksi alurnya. ZIP ringkas tidak menyertakan bobot DistilBERT yang besar; output inference ada di notebook, dan pelatihan dapat membuat kembali bobot tersebut.

Penilaian akhir tetap bergantung pada kesesuaian seluruh kriteria dan pemeriksaan reviewer. Angka target 85% dan 92% harus dibedakan dari angka hasil aktual.
