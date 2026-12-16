"""
Pelatihan & evaluasi K-Means - Segmentasi Pelanggan Mall
Jalankan : python train_kmeans.py
Dataset  : data/Mall_Customers.csv  (Kaggle: Mall Customer Segmentation Data)

Mengikuti materi Klasterisasi & Evaluasi Model Klasterisasi:
K-Means manual (Euclidean Distance, sentroid awal dari objek data, iterasi sampai
konvergen) -> evaluasi Silhouette, Calinski-Harabasz, Davies-Bouldin -> simpan model.
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

K = 5
INIT_ID = [4, 138, 52, 198, 69]     # CustomerID untuk sentroid awal (sama dengan file Excel)
FITUR = ["Income", "Spending"]

# 1. Load data -------------------------------------------------------------
try:
    df = pd.read_csv("data/Mall_Customers.csv")
except FileNotFoundError:
    raise SystemExit("Error: File 'data/Mall_Customers.csv' tidak ditemukan!")

df = df.rename(columns={"Genre": "Gender", "Annual Income (k$)": "Income", "Spending Score (1-100)": "Spending"})
print(df.head())
print("\nMissing value:\n", df.isna().sum())
X = df[FITUR].values.astype(float)


# 2. K-Means manual --------------------------------------------------------
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def k_means_manual(data, init_centroids, max_iters=100):
    centroids = np.array(init_centroids, dtype=float)
    k = len(centroids)
    prev, riwayat = None, []
    for it in range(1, max_iters + 1):
        jarak = np.array([[euclidean_distance(p, c) for c in centroids] for p in data])
        labels = jarak.argmin(axis=1)
        jmin = jarak.min(axis=1)
        berubah = None if prev is None else int(np.sum(labels != prev))
        riwayat.append({"Iterasi": it, "SSE (sum d^2)": float(np.sum(jmin ** 2)),
                        "Sum jarak min": float(np.sum(jmin)), "Anggota berubah": berubah})
        if prev is not None and berubah == 0:      # konvergen
            break
        prev = labels
        centroids = np.array([data[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                              for j in range(k)])
    return labels, centroids, pd.DataFrame(riwayat)


init_centroids = df.set_index("CustomerID").loc[INIT_ID, FITUR].values
labels, centroids, riwayat = k_means_manual(X, init_centroids)
print("\nRiwayat iterasi:\n", riwayat.round(2).to_string(index=False))
print("Konvergen pada iterasi ke-", len(riwayat))


# 3. Evaluasi manual -------------------------------------------------------
def silhouette_manual(X, labels):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    S = np.zeros(len(X))
    for i in range(len(X)):
        sama = labels == labels[i]
        sama[i] = False
        a = D[i, sama].mean()
        b = min(D[i, labels == c].mean() for c in np.unique(labels) if c != labels[i])
        S[i] = (b - a) / max(a, b)
    return S.mean()


def calinski_harabasz_manual(X, labels):
    n, ks = len(X), np.unique(labels)
    pusat = X.mean(axis=0)
    bcv = wcv = 0.0
    for c in ks:
        t = X[labels == c]
        ci = t.mean(axis=0)
        bcv += len(t) * np.sum((ci - pusat) ** 2)
        wcv += np.sum((t - ci) ** 2)
    return (bcv / (len(ks) - 1)) * ((n - len(ks)) / wcv)


def davies_bouldin_manual(X, labels):
    ks = np.unique(labels)
    pusat = np.array([X[labels == c].mean(axis=0) for c in ks])
    s = np.array([np.mean([euclidean_distance(p, pusat[i]) for p in X[labels == c]]) for i, c in enumerate(ks)])
    return np.mean([max((s[i] + s[j]) / euclidean_distance(pusat[i], pusat[j])
                        for j in range(len(ks)) if j != i) for i in range(len(ks))])


metrik = {
    "silhouette": float(silhouette_manual(X, labels)),
    "calinski_harabasz": float(calinski_harabasz_manual(X, labels)),
    "davies_bouldin": float(davies_bouldin_manual(X, labels)),
    "sse": float(riwayat["SSE (sum d^2)"].iloc[-1]),
    "iterasi_konvergen": int(len(riwayat)),
    "k": K,
}
sk = (silhouette_score(X, labels), calinski_harabasz_score(X, labels), davies_bouldin_score(X, labels))
print("\nEvaluasi (manual | scikit-learn):")
print(f"Silhouette        : {metrik['silhouette']:.4f} | {sk[0]:.4f}")
print(f"Calinski-Harabasz : {metrik['calinski_harabasz']:.4f} | {sk[1]:.4f}")
print(f"Davies-Bouldin    : {metrik['davies_bouldin']:.4f} | {sk[2]:.4f}")

# 4. Pemilihan k (pembanding) ----------------------------------------------
rows = []
for k in range(2, 9):
    m = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
    rows.append({"k": k, "SSE": m.inertia_, "Silhouette": silhouette_score(X, m.labels_),
                 "Calinski-Harabasz": calinski_harabasz_score(X, m.labels_),
                 "Davies-Bouldin": davies_bouldin_score(X, m.labels_)})
df_k = pd.DataFrame(rows)
print("\nPemilihan k:\n", df_k.round(4).to_string(index=False))
df_k.to_csv("hasil_evaluasi_k.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(df_k["k"], df_k["SSE"], marker="o"); ax[0].set_title("Elbow (SSE)"); ax[0].set_xlabel("k")
ax[1].plot(df_k["k"], df_k["Silhouette"], marker="o", color="green"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig("grafik_elbow_silhouette.png", dpi=150); plt.close()

# 5. Profil & penamaan segmen (ambang = asumsi penulis) --------------------
def level(v, bawah, atas):
    return "rendah" if v < bawah else ("tinggi" if v > atas else "sedang")

NAMA = {
    ("rendah", "rendah"): ("Hemat", "Pendapatan rendah & belanja rendah: voucher kecil dan promo harga hemat."),
    ("rendah", "tinggi"): ("Impulsif", "Pendapatan rendah tapi belanja tinggi: flash sale, bundling, cashback kecil."),
    ("sedang", "sedang"): ("Standar", "Pendapatan & belanja sedang: program poin dan promo reguler."),
    ("tinggi", "rendah"): ("Potensial", "Pendapatan tinggi tapi belanja rendah: promo personal dan produk premium."),
    ("tinggi", "tinggi"): ("Sultan", "Pendapatan & belanja tinggi: layanan VIP dan penawaran eksklusif."),
}
df["Cluster"] = labels
profil = {}
for i, (inc, spd) in enumerate(centroids):
    nama, saran = NAMA.get((level(inc, 40, 70), level(spd, 40, 60)),
                           (f"Klaster {i}", "Tentukan strategi berdasarkan profil klaster."))
    profil[str(i)] = {"nama": nama, "saran": saran,
                      "pusat_income": round(float(inc), 2), "pusat_spending": round(float(spd), 2),
                      "jumlah": int((labels == i).sum()),
                      "rata2_umur": round(float(df.loc[df["Cluster"] == i, "Age"].mean()), 1)}
print("\nProfil klaster:")
for k_, v in profil.items():
    print(k_, v)

plt.figure(figsize=(7, 5))
plt.scatter(df["Income"], df["Spending"], c=df["Cluster"], cmap="tab10", s=40)
plt.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=200, label="Sentroid")
plt.xlabel("Annual Income (k$)"); plt.ylabel("Spending Score (1-100)")
plt.title("Hasil K-Means (k = 5)"); plt.legend()
plt.tight_layout(); plt.savefig("grafik_klaster.png", dpi=150); plt.close()

# 6. Simpan model untuk Streamlit ------------------------------------------
model = KMeans(n_clusters=K, init=init_centroids, n_init=1, random_state=0).fit(X)
assert (model.labels_ == labels).all(), "Hasil scikit-learn berbeda dari K-Means manual"
os.makedirs("data", exist_ok=True)
joblib.dump({"scaler": FunctionTransformer(), "model": model}, "model_kmeans_mall.joblib")
with open("profil_klaster.json", "w", encoding="utf-8") as f:
    json.dump(profil, f, ensure_ascii=False, indent=2)
with open("metrik_evaluasi.json", "w", encoding="utf-8") as f:
    json.dump(metrik, f, indent=2)
df[["CustomerID", "Gender", "Age", "Income", "Spending", "Cluster"]].to_csv("data/hasil_klaster.csv", index=False)
print("\nModel, profil, metrik, dan hasil klaster berhasil disimpan.")
