"""Demo prediksi pilihan metode kontrasepsi (Kelompok 6).
Jalankan dari akar repositori:  streamlit run app/app.py
Memuat models/model_final.joblib; tidak melatih ulang.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent.parent
LOW_CONFIDENCE = 0.50   # di bawah ini, tampilkan peringatan keyakinan rendah

CLASS_LABEL = {1: "Tidak memakai kontrasepsi", 2: "Metode jangka panjang", 3: "Metode jangka pendek"}
EDU = {1: "1 (rendah)", 2: "2", 3: "3", 4: "4 (tinggi)"}
LEVEL = {1: "1 (rendah)", 2: "2", 3: "3", 4: "4 (tinggi)"}
OPTIONS = {
    "wife_edu": ("Pendidikan istri", EDU),
    "husband_edu": ("Pendidikan suami", EDU),
    "wife_religion": ("Agama istri", {0: "Non-Islam", 1: "Islam"}),
    "wife_working": ("Istri bekerja", {0: "Ya", 1: "Tidak"}),
    "husband_occ": ("Pekerjaan suami (kode 1–4)", {1: "1", 2: "2", 3: "3", 4: "4"}),
    "standard_of_living": ("Standar hidup", LEVEL),
    "media_exposure": ("Paparan media", {0: "Baik", 1: "Kurang baik"}),
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "models" / "model_final.joblib")
    info = json.loads((BASE / "models" / "feature_info.json").read_text(encoding="utf-8"))
    return model, info


def validate(values, info):
    """Kembalikan daftar pesan galat; kosong bila input valid."""
    errors = []
    names = {"wife_age": "Umur istri", "num_children": "Jumlah anak"}
    for col, rule in info["numeric"].items():
        v = values[col]
        if not (rule["min"] <= v <= rule["max"]):
            errors.append(f"{names[col]} harus antara {rule['min']} dan {rule['max']} "
                          f"(Anda mengisi {v}).")
    for col, allowed in info["categorical"].items():
        if values[col] not in allowed:
            errors.append(f"Nilai {col} tidak dikenal: {values[col]}.")
    return errors


st.set_page_config(page_title="Prediksi Pilihan Kontrasepsi", page_icon="📊")
st.title("Prediksi Pilihan Metode Kontrasepsi")
st.caption("Untuk membantu perencana program KB melihat pola kelompok, "
           "bukan untuk keputusan tentang individu. Data latih: survei Indonesia 1987.")

try:
    model, info = load_artifacts()
except FileNotFoundError:
    st.error("Berkas model belum ada. Jalankan sel penyimpanan model di notebook terlebih dahulu.")
    st.stop()

col1, col2 = st.columns(2)
values = {}
with col1:
    values["wife_age"] = st.number_input("Umur istri (tahun)", min_value=0, max_value=120, value=32, step=1)
    values["num_children"] = st.number_input("Jumlah anak", min_value=-10, max_value=50, value=3, step=1)
    for col in ["wife_edu", "husband_edu", "husband_occ"]:
        label, opts = OPTIONS[col]
        values[col] = st.selectbox(label, list(opts), format_func=opts.get,
                                   index=min(2, len(opts) - 1), key=col)
with col2:
    for col in ["wife_religion", "wife_working", "standard_of_living", "media_exposure"]:
        label, opts = OPTIONS[col]
        default = 1 if col == "wife_religion" else min(2, len(opts) - 1)
        values[col] = st.selectbox(label, list(opts), format_func=opts.get, index=default, key=col)

if st.button("Prediksi", type="primary"):
    errors = validate(values, info)
    if errors:
        for e in errors:
            st.error(e)
        st.info("Perbaiki isian di atas. Model tidak dijalankan untuk input yang tidak valid.")
    else:
        row = pd.DataFrame([values])[info["columns"]]      # urutan kolom sama seperti saat latih
        proba = model.predict_proba(row)[0]
        classes = [int(c) for c in model.classes_]
        best = classes[int(proba.argmax())]
        st.subheader(f"Tebakan: {CLASS_LABEL[best]}")
        st.write(f"Tingkat keyakinan: **{proba.max():.0%}**")
        if proba.max() < LOW_CONFIDENCE:
            st.warning("Keyakinan model rendah: peluang antarkelas berdekatan. "
                       "Perlakukan hasil ini sebagai petunjuk lemah.")
        st.dataframe(pd.DataFrame({"Kelas": [CLASS_LABEL[c] for c in classes],
                                   "Probabilitas": [f"{p:.1%}" for p in proba]}),
                     hide_index=True)
        st.bar_chart(pd.Series(proba, index=[CLASS_LABEL[c] for c in classes]))
