## Prasyarat
- Python 3.11
- Rust toolchain (`rustup` / `cargo`) — khusus Windows, pastikan **Visual Studio C++ Build Tools** sudah terpasang agar `maturin` bisa melakukan kompilasi.

## Instalasi & Build Engine Rust
1. Buat virtual environment & aktifkan:
   - macOS/Linux: `python3.11 -m venv venv && source venv/bin/activate`
   - Windows: `py -3.11 -m venv venv && venv\Scripts\activate`
2. Instal dependensi Python:
   `pip install maturin numpy==1.26.4 scikit-learn onnx opencv-python==4.11.0.86 mediapipe==0.10.21 pyvirtualcam`
3. Compile modul native Rust:
   `cd rust-engine && maturin develop --release && cd ..`
4. Verifikasi modul Rust:
   `python -c "import bisindo_engine; print(len(bisindo_engine.extract_features(None, None)))"`
   (Harus mencetak `122`)

## Merekam Dataset
1. Jalankan `python 1_record_data.py`.
2. Masukkan nama perekam dan indeks kamera.
3. Rekam semua huruf (`A, C, L, U, V, M, N, T`), lalu push hasilnya:
   `git add data/ && git commit -m "add dataset <nama>" && git push`