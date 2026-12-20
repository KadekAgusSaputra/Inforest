---
title: Inforest
emoji: 🌳
colorFrom: green
colorTo: green
sdk: docker
app_port: 7860
---

# Inforest — Pantau Kondisi Hutan Indonesia

Website dan API (FastAPI) untuk menampilkan profil pemicu kehilangan tutupan pohon
per provinsi dan kabupaten/kota di Indonesia (2001–2025), dengan prediksi dari model Random Forest.

Model dan dokumentasi analisis ada di repositori: https://github.com/KadekAgusSaputra/Deforestasi

## Menjalankan lokal

```
pip install -r requirements.txt
uvicorn app:app --reload
```

Buka http://127.0.0.1:8000 (website) dan http://127.0.0.1:8000/docs (API).

Prediksi bersifat arahan awal dan perlu verifikasi lapangan.
