# SAVIRA

**Super-Resolusi Citra Satelit 4x Berbasis Blind Transfer Learning Real-ESRGAN**

## Latar Belakang

Citra satelit beresolusi rendah sering kali buram, berkabut, dan kurang detail sehingga menyulitkan analisis penginderaan jauh seperti pemetaan lahan, bangunan, dan jalan. Citra beresolusi tinggi umumnya mahal dan tidak selalu tersedia.

SAVIRA dikembangkan untuk meningkatkan resolusi citra satelit hingga **4 kali lipat** menggunakan pendekatan *transfer learning* dari **Real-ESRGAN** (generator *RRDBNet*). Model dilatih ulang pada dataset **LoveDA** dengan koreksi kabut atmosfer (*dehazing*), kerugian spektrum frekuensi *2D FFT*, gradien *Sobel*, perseptual *VGG-19*, serta diskriminator *U-Net GAN*. Hasilnya disajikan melalui antarmuka web **Streamlit** yang sederhana.

## Struktur Folder

```
SAVIRA/
├── .streamlit/
│   └── config.toml              # Konfigurasi tema dan server Streamlit
├── core/
│   ├── __init__.py
│   └── model.py                 # Arsitektur RRDBNet, pemuatan model, dan inferensi
├── Evaluation_Results/          # Metrik evaluasi, kurva pelatihan, perbandingan visual
├── Inference_Outputs/           # Hasil citra yang ditingkatkan dari aplikasi
├── Model_Checkpoints/           # Bobot model hasil pelatihan (final_model.pth, dll.)
├── Pretrained_Weights/          # Bobot pra-latih Real-ESRGAN
├── app.py                       # Aplikasi web Streamlit
├── SAVIRA_Model_ESRGAN.ipynb    # Notebook pelatihan dan evaluasi model
├── requirements.txt             # Daftar dependensi Python
└── README.md
```

## Instalasi

1. **Clone repositori**

   ```bash
   git clone https://github.com/rizkimauln/SAVIRA.git
   cd SAVIRA
   ```

2. **Buat dan aktifkan virtual environment**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependensi**

   ```bash
   pip install -r requirements.txt
   ```

4. **Siapkan bobot model**

   Pastikan file berikut tersedia:

   - `Model_Checkpoints/final_model.pth`
   - `Pretrained_Weights/pretrained_model.pth`

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

Buka `http://localhost:8501` di browser, unggah citra satelit (PNG, JPG, TIF, atau WEBP), lalu jalankan proses super-resolusi.

## Pelatihan Model (Opsional)

Proses pelatihan dan evaluasi model ada di notebook `SAVIRA_Model_ESRGAN.ipynb`. Notebook ini dirancang untuk dijalankan di **Google Colab** dengan GPU **NVIDIA Tesla T4**.
