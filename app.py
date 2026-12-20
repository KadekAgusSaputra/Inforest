"""Backend Inforest: melayani data provinsi, daftar kabupaten, dan prediksi model."""
import re
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

BASE = Path(__file__).parent
paket = joblib.load(BASE / "model_profil_deforestasi.pkl")      # dimuat SEKALI saat server menyala
MODEL, FITUR = paket["model"], paket["fitur"]
data = pd.read_csv(BASE / "data_kabupaten_final.csv")
hasil = pd.read_csv(BASE / "hasil_prediksi_rekomendasi.csv")     # prediksi out-of-fold + rekomendasi

AMBANG_AGRI, AMBANG_EKS, AMBANG_MIN_HA = 0.50, 0.35, 100          # sama dengan notebook 1
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

def kelas_dan_aturan(nama, loss, agri, eks):
    """Terapkan aturan label yang sama pada total provinsi."""
    if loss < AMBANG_MIN_HA:
        return "Risiko Rendah", f"Total hutan yang berkurang hanya {loss:,.0f} hektare (di bawah 100 ha), sehingga masuk Risiko Rendah.".replace(",", ".")
    if agri >= AMBANG_AGRI:
        return "Pertanian Permanen", f"Sebanyak {agri:.0%} hutan yang berkurang di {nama} berasal dari pertanian/kebun permanen (syarat minimal 50%)."
    if eks >= AMBANG_EKS:
        return "Kebakaran/Logging/Tambang", f"Gabungan kebakaran, penebangan kayu, dan tambang mencapai {eks:.0%}, melewati batas minimal 35%."
    return "Campuran/Lainnya", f"Tidak ada satu penyebab yang melewati batas utama (pertanian {agri:.0%}, kebakaran/logging/tambang {eks:.0%})."

def bangun_provinsi():
    g = data.groupby("subnational1").sum(numeric_only=True)
    out = []
    for nama, r in g.iterrows():
        tot = r["drv_total_ha"]
        agri = r["drv_pertanian_permanen"] / tot if tot else 0
        eks = (r["drv_kebakaran"] + r["drv_logging"] + r["drv_tambang_energi"]) / tot if tot else 0
        kelas, aturan = kelas_dan_aturan(nama, r["loss_total_ha"], agri, eks)
        a, e = round(agri * 100), round(eks * 100)
        out.append({"id": slug(nama), "province": nama, "loss": round(r["loss_total_ha"]),
                    "predictedClass": kelas, "ruleMatched": aturan,
                    "drivers": {"agri": a, "fireLogMine": e, "other": max(0, 100 - a - e) if tot else 100}})
    return sorted(out, key=lambda x: -x["loss"])

PROVINSI = bangun_provinsi()
app = FastAPI(title="Inforest API")

@app.get("/api/provinsi")
def provinsi():
    return PROVINSI

@app.get("/api/provinsi/{pid}/kabupaten")
def kabupaten(pid: str):
    nama = next((p["province"] for p in PROVINSI if p["id"] == pid), None)
    if nama is None:
        raise HTTPException(404, "Provinsi tidak ditemukan")
    d = hasil[hasil["provinsi"] == nama].sort_values("loss_total_ha", ascending=False)
    return [{"nama": r.kabupaten_kota, "loss": round(r.loss_total_ha), "profil": r.prediksi_profil,
             "keyakinan": r.keyakinan} for r in d.itertuples()]

@app.post("/api/prediksi")
def prediksi(fitur: dict):
    """Prediksi wilayah baru dari 15 fitur (panggilan langsung ke model)."""
    kurang = [f for f in FITUR if f not in fitur]
    if kurang:
        raise HTTPException(422, f"Fitur belum lengkap: {kurang}")
    p = MODEL.predict_proba(pd.DataFrame([fitur])[FITUR])[0]
    profil = str(MODEL.classes_[p.argmax()])
    return {"profil": profil, "keyakinan": round(float(p.max()), 2),
            "probabilitas": {str(k): round(float(v), 2) for k, v in zip(MODEL.classes_, p)},
            "catatan": "Perlu verifikasi lapangan sebelum tindakan"}

@app.get("/")
def beranda():
    return FileResponse(BASE / "static" / "index.html")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
