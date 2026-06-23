import json

import pandas as pd
import pickle
import streamlit as st

st.set_page_config(
    page_title="Prediksi Harga Beras Nasional",
    page_icon="🌾",
    layout="centered",
)

# ---------- Load model & metadata ----------
@st.cache_resource
def load_model():
    with open("model_beras.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metadata():
    try:
        with open("model_metadata.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


model = load_model()
meta = load_metadata()

# ---------- Header ----------
st.title("🌾 Prediksi Harga Beras Nasional")
st.markdown(
    "Aplikasi ini memprediksi **harga rata-rata beras medium nasional** "
    "berdasarkan harga cabai rawit merah, bawang merah, telur ayam ras, "
    "dan kurs USD/IDR, menggunakan model **Random Forest Regressor**."
)

if meta:
    c1, c2, c3 = st.columns(3)
    c1.metric("R² (test)", f"{meta['r2']:.3f}")
    c2.metric("MAE", f"Rp {meta['mae']:,.0f}")
    c3.metric("RMSE", f"Rp {meta['rmse']:,.0f}")
    st.caption(
        f"Dilatih dari {meta['n_samples']} hari data ({meta['date_range'][0]} "
        f"s/d {meta['date_range'][1]})."
    )

st.divider()

# ---------- Form input ----------
st.subheader("Masukkan Data Harga")

ranges = meta["feature_ranges"] if meta else {}

def hint(key):
    if key in ranges:
        lo, hi = ranges[key]
        return f"Data historis: Rp {lo:,.0f} – Rp {hi:,.0f}"
    return ""

col1, col2 = st.columns(2)

with col1:
    cabai = st.number_input(
        "Harga Cabai Rawit Merah (Rp/kg)",
        min_value=0.0,
        value=60000.0,
        step=500.0,
        help=hint("Cabai"),
    )
    bawang = st.number_input(
        "Harga Bawang Merah (Rp/kg)",
        min_value=0.0,
        value=36000.0,
        step=500.0,
        help=hint("Bawang"),
    )

with col2:
    telur = st.number_input(
        "Harga Telur Ayam Ras (Rp/kg)",
        min_value=0.0,
        value=29000.0,
        step=500.0,
        help=hint("Telur"),
    )
    usd = st.number_input(
        "Kurs USD/IDR (Rp)",
        min_value=0.0,
        value=15300.0,
        step=50.0,
        help=hint("USD_IDR"),
    )

predict_clicked = st.button("🔍 Prediksi Harga Beras", use_container_width=True, type="primary")

# ---------- Peringatan ekstrapolasi ----------
def out_of_range_warnings():
    warnings = []
    checks = {"Cabai": cabai, "Bawang": bawang, "Telur": telur, "USD_IDR": usd}
    for key, val in checks.items():
        if key in ranges:
            lo, hi = ranges[key]
            if val < lo or val > hi:
                warnings.append(
                    f"- **{key}**: Rp {val:,.0f} di luar rentang data historis "
                    f"(Rp {lo:,.0f} – Rp {hi:,.0f})"
                )
    return warnings

if predict_clicked:
    data_baru = pd.DataFrame({
        "Cabai": [cabai],
        "Bawang": [bawang],
        "Telur": [telur],
        "USD_IDR": [usd],
    })

    hasil = model.predict(data_baru)[0]

    st.success(f"### Prediksi Harga Beras Medium ≈ Rp {hasil:,.0f} / kg")

    warns = out_of_range_warnings()
    if warns:
        st.warning(
            "Beberapa input berada di luar rentang data historis yang dipakai "
            "untuk melatih model. Hasil prediksi pada kondisi ini bersifat "
            "ekstrapolasi dan kurang dapat diandalkan:\n" + "\n".join(warns)
        )

st.divider()

# ---------- Info tambahan ----------
with st.expander("ℹ️ Tentang Model"):
    st.markdown(
        "**Algoritma:** Random Forest Regressor (hyperparameter dituning dengan GridSearchCV)\n\n"
        "**Fitur input:**\n"
        "- Harga Cabai Rawit Merah\n"
        "- Harga Bawang Merah\n"
        "- Harga Telur Ayam Ras\n"
        "- Kurs USD/IDR\n\n"
        "**Target:** Harga rata-rata Beras Medium nasional"
    )
    if meta:
        st.markdown("**Tingkat pengaruh fitur terhadap prediksi (feature importance):**")
        imp_df = pd.DataFrame(
            sorted(meta["feature_importance"].items(), key=lambda x: -x[1]),
            columns=["Fitur", "Importance"],
        )
        st.bar_chart(imp_df.set_index("Fitur"))
        st.caption(
            "Kurs USD/IDR dan harga telur memberikan kontribusi terbesar terhadap "
            "prediksi harga beras pada model ini."
        )

    st.markdown(
        "**Catatan metodologis:** evaluasi cross-validation pada data ini "
        "menunjukkan hasil yang jauh lebih rendah dibanding skor pada split "
        "train-test acak. Ini mengindikasikan model mungkin kurang andal untuk "
        "memprediksi periode waktu yang benar-benar baru (di luar pola historis "
        "yang sudah dipelajari), karena data bersifat *time series* dan sangat "
        "dipengaruhi tren waktu, bukan hanya hubungan antar-variabel."
    )

st.caption("Dibuat dengan Streamlit · Model: Random Forest Regressor")
