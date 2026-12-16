# Rock Paper Scissors AI

Game suit batu-kertas-gunting menggunakan webcam, MediaPipe Hands, dan model YOLO.

## Menjalankan di Windows

1. Pastikan Python sudah terpasang dan webcam dapat digunakan.
2. Dari folder repository, buat dan aktifkan virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Pasang dependensi dan jalankan game:

   ```powershell
   python -m pip install -r requirements.txt
   python .\rps_webcam_game_fixed.py
   ```

Model YOLO tersedia di `weights/best.pt`. Model hand-landmarker MediaPipe akan
diunduh otomatis saat pertama kali dijalankan, jadi perlu koneksi internet.

## Kontrol

- **Space**: mulai ronde
- **R**: reset skor
- **Q**: keluar