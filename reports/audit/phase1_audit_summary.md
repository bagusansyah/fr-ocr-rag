# Phase 1 — Dataset Audit Summary

## 1. Tujuan
Mendokumentasikan inventarisasi, format, duplikasi, dan keterbacaan awal
dokumen untuk penelitian perbandingan Visual RAG dan Text RAG.

## 2. Inventarisasi Dataset
Dataset berisi 300 path, masing-masing 100 path untuk IHSG, NASDAQ, dan SP500.

| Kelompok | PDF | DOCX | MIME/email | Total |
|---|---:|---:|---:|---:|
| IHSG | 100 | 0 | 0 | 100 |
| NASDAQ | 75 | 4 | 21 | 100 |
| SP500 | 75 | 4 | 21 | 100 |
| Total | 250 | 8 | 42 | 300 |

## 3. Duplikasi
Audit hash mengidentifikasi 100 pasangan file identik lintas NASDAQ dan SP500.
Dataset memiliki 200 identitas file unik dari 300 path.

File asli dipertahankan. Metadata kelompok pasar harus tetap tersedia.
Salinan identik tidak boleh dianggap sebagai observasi independen ketika
menghitung hasil evaluasi gabungan.

## 4. Validasi Konten
Validasi awal menggunakan pypdf menghasilkan:
- TEXT_FOUND: 298 dokumen.
- NO_TEXT: 2 dokumen.
- Total: 300 dokumen.

Dua dokumen NO_TEXT:
- LAPORAN-PUBLIKASI-BULAN-OKT-2022.pdf
- LAPORAN-PUBLIKASI-NOV-2022.pdf

Kedua PDF merupakan laporan keuangan berbentuk tabel dan terdiri dari
empat halaman. pypdf tidak mengekstrak teks dari halaman-halamannya.
Temuan ini tidak berarti dokumen kosong. Untuk jalur Text RAG, evaluasi
OCR diperlukan. Jalur Visual RAG dapat memproses representasi visual halaman.

## 5. Batasan
- TEXT_FOUND hanya menunjukkan bahwa ekstraktor mendeteksi teks, bukan
  bahwa seluruh teks atau tabel berhasil diekstrak secara akurat.
- Audit ini belum mengukur kualitas OCR, retrieval, atau jawaban RAG.
- Jumlah path dan jumlah identitas file unik merupakan metrik yang berbeda.

## 6. Keputusan
- Pertahankan semua file asli.
- Pertahankan metadata kelompok pasar.
- Dokumentasikan dan kendalikan duplikasi pada pembentukan dataset evaluasi.
- Uji OCR untuk dokumen yang tidak menghasilkan teks.
- Tetapkan dokumen evaluasi dan ground truth sebelum membandingkan Visual RAG
  dengan Text RAG.

## 7. Status
Audit inventarisasi, format, hash, dan validasi awal telah dijalankan.
Phase 1 dapat ditutup setelah laporan ini diverifikasi terhadap CSV sumber
dan aturan dataset evaluasi ditetapkan.dan aturan dataset evaluasi ditetapkan.
