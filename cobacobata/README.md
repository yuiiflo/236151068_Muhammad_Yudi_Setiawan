# Revisi v5 - EDA Data, Encoding, Agregat, dan Fitur

Perubahan utama pada versi ini:

1. Tahap 4 diganti menjadi **EDA Data & Fitur**.
2. EDA tidak hanya menampilkan tren bulanan, tetapi mengikuti alur data:
   - data harian setelah cleaning,
   - distribusi encoding kode presensi,
   - agregasi bulanan,
   - statistik fitur global dan fitur K-Means.
3. Ditambahkan grafik EDA:
   - distribusi kategori presensi setelah encoding,
   - tren persentase hadir/absen/izin-cuti bulanan,
   - jumlah karyawan aktif per bulan,
   - boxplot sebaran persentase hadir antar karyawan,
   - scatter fitur atensi dan risiko sebelum Min-Max,
   - boxplot skor transformasi fitur K-Means.
4. Step 9 tetap menjadi **Analisis dan Interpretasi Klaster** sesuai revisi sebelumnya.
5. Warning Matplotlib pada boxplot sudah diperbaiki dengan `tick_labels`.

Catatan pemakaian:
- Jalankan aplikasi dari folder project.
- Urutan aman: Import File -> Cleaning -> Encoding, Agregasi & Fitur -> EDA Data & Fitur -> Normalisasi -> Elbow & Silhouette -> Clustering Final -> Analisis Klaster.
