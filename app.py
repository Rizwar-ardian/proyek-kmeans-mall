"""
Aplikasi Streamlit - SPK Segmentasi Pelanggan Mall (K-Means)
Jalankan: streamlit run app.py
Prasyarat: jalankan `python train_kmeans.py` dulu agar file model tersedia.
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit  as st

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="SPK Segmentasi Pelanggan Mall", page_icon="🛍️", layout="centered")


@st.cache_resource
def muat_semua():
    paket = joblib.load(os.path.join(BASE, "model_kmeans_mall.joblib"))
    with open(os.path.join(BASE, "profil_klaster.json"), encoding="utf-8") as f:
        profil = json.load(f)
    with open(os.path.join(BASE, "metrik_evaluasi.json"), encoding="utf-8") as f:
        metrik = json.load(f)
    data = pd.read_csv(os.path.join(BASE, "data", "hasil_klaster.csv"))
    return paket["scaler"], paket["model"], profil, metrik, data


try:
    scaler, model, profil, metrik, data = muat_semua()
except FileNotFoundError:
    st.error("File model belum ada. Jalankan `python train_kmeans.py` terlebih dahulu.")
    st.stop()

st.title("SPK Segmentasi Pelanggan Mall")
st.write("Masukkan data pelanggan untuk mengetahui segmennya dan strategi promosi yang disarankan "
         "(model: K-Means, k = %d)." % metrik["k"])

tab1, tab2 = st.tabs(["Prediksi Segmen", "Profil & Evaluasi Model"])

with tab1:
    c1, c2 = st.columns(2)
    income = c1.number_input("Pendapatan tahunan (k$)", min_value=0, max_value=200, value=60, step=1)
    spending = c2.number_input("Spending score (1-100)", min_value=1, max_value=100, value=50, step=1)

    if st.button("Tentukan Segmen", type="primary"):
        titik = scaler.transform(np.array([[income, spending]], dtype=float))
        k = str(int(model.predict(titik)[0]))
        p = profil[k]
        jarak = float(np.linalg.norm(titik - model.cluster_centers_[int(k)]))

        st.success(f"Segmen: **{p['nama']}** (Klaster {int(k) + 1})")
        st.info(f"Saran strategi promosi: {p['saran']}")
        st.caption(f"Jarak ke sentroid klaster: {jarak:.2f} | Anggota klaster: {p['jumlah']} pelanggan "
                   f"| Rata-rata usia: {p['rata2_umur']} tahun")

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        for i in sorted(profil, key=int):
            sub = data[data["Cluster"] == int(i)]
            ax.scatter(sub["Income"], sub["Spending"], s=25, alpha=0.7, label=profil[i]["nama"])
        ax.scatter(income, spending, c="red", marker="*", s=350, edgecolors="black", label="Pelanggan baru")
        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score (1-100)")
        ax.legend(fontsize=8)
        st.pyplot(fig)

with tab2:
    st.subheader("Profil semua klaster")
    tabel = pd.DataFrame(profil).T.loc[sorted(profil, key=int),
                                       ["nama", "jumlah", "pusat_income", "pusat_spending", "rata2_umur", "saran"]]
    tabel.index = [int(i) + 1 for i in tabel.index]
    tabel.index.name = "Klaster"
    st.dataframe(tabel, use_container_width=True)

    st.subheader("Evaluasi model")
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette (makin dekat +1 makin baik)", f"{metrik['silhouette']:.4f}")
    m2.metric("Calinski-Harabasz (makin tinggi makin baik)", f"{metrik['calinski_harabasz']:.2f}")
    m3.metric("Davies-Bouldin (makin rendah makin baik)", f"{metrik['davies_bouldin']:.4f}")
    st.caption(f"Konvergen pada iterasi ke-{metrik['iterasi_konvergen']} dengan SSE akhir {metrik['sse']:,.2f}.")
    st.caption("Catatan: dataset publik (bukan data mall riil); nama segmen dan saran promosi memakai ambang "
               "asumsi penulis.")
