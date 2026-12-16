# SPK Segmentasi Pelanggan Mall (K-Means + Streamlit)

Isi folder:
- `data/Mall_Customers.csv`  : dataset (200 pelanggan)
- `KMeans_Mall_Customers.ipynb` : notebook (K-Means manual, evaluasi, simpan model)
- `train_kmeans.py`          : versi skrip dari notebook, menghasilkan file model
- `app.py`                   : aplikasi Streamlit
- `KMeans_Segmentasi_Pelanggan_Mall.xlsx` : perhitungan iterasi & evaluasi berbasis rumus Excel

Cara menjalankan:
1. `pip install -r requirements.txt`
2. `python train_kmeans.py`   (membuat model_kmeans_mall.joblib, profil_klaster.json, metrik_evaluasi.json, data/hasil_klaster.csv)
3. `streamlit run app.py`     (buka http://localhost:8501/)

Pakai salah satu: notebook ATAU train_kmeans.py (keduanya menghasilkan file model yang sama).
