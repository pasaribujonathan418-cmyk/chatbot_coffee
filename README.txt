================================================================
  KOPIKU CAFE - CHATBOT PESANAN BERBASIS TEKS
  Tugas Akhir Mata Kuliah Pengolahan Bahasa Natural (T19203)
================================================================

ANGGOTA KELOMPOK 8
------------------
- Jonathan Satriani Gracio Andrianto / 71230978
- Anto Jonathan Pasaribu / 71231044

DESKRIPSI
---------
Program chatbot berbasis teks untuk Kopiku Cafe yang mampu
merespons pertanyaan pengguna terkait kategori makanan, kategori
minuman, harga item, dan proses pemesanan (order).

Chatbot ini mengimplementasikan arsitektur Dialogue System standar:
  NLU (Natural Language Understanding)
    -> Dialogue Manager (Frame-based)
    -> NLG (Natural Language Generation)

STRUKTUR FILE
-------------
chatbot_core.py     : Kode utama OOP (NLU, Frame, FrameManager, NLG, ChatBot)
menu_data.json      : Data menu, konfigurasi intent, dan trigger kata kunci
app.py              : Antarmuka web GUI (Streamlit)
README.txt          : File ini
requirements.txt    : Daftar pustaka Python yang diperlukan

CARA MENJALANKAN (Mode CLI / Terminal)
---------------------------------------
1. Buka terminal/command prompt
2. Arahkan ke direktori chatbot:
     cd D:\chatbot
3. Jalankan:
     python chatbot_core.py
4. Chatbot akan berjalan di terminal. Ketik pesan dan chatbot
   akan merespons secara langsung.
5. Ketik 'selesai' untuk keluar dari program.

CARA MENJALANKAN (Mode GUI / Web)
---------------------------------------
1. Buka terminal/command prompt
2. Arahkan ke direktori chatbot:
     cd D:\chatbot
3. Jalankan:
     streamlit run app.py
4. Browser akan terbuka secara otomatis menampilkan antarmuka
   chat chatbot.
5. Untuk keluar, tekan Ctrl+C di terminal.

INSTALASI DEPENDENSI
--------------------
Pastikan Python 3.8+ sudah terinstal. Kemudian jalankan:
     pip install -r requirements.txt

FITUR CHATBOT
-------------
1. Natural Language Understanding (NLU)
   - Menggunakan Regex + keyword matching
   - Mengenali 10 intent: salam, cek_menu, rekomendasi, pesan,
     konfirmasi, tolak, cek_harga, bantuan, terima_kasih, keluar
   - Mengekstrak entities: item, ukuran, kuantitas, kategori
   - Menangani disfluencies (filler words seperti "eee", "emm")

2. Dialogue Manager (Frame-based)
   - Frame dengan slots: intent, kategori, item, ukuran, kuantitas
   - Transisi state: INIT -> ORDERING -> NEED_CONFIRM -> COMPLETED
   - Menyimpan riwayat pesanan

3. Error Handling & Confirmation
   - Explicit Confirmation: chatbot mengulang pesanan dan meminta
     konfirmasi sebelum memproses ("Jadi, Anda memesan 2 Nasi Goreng,
     apakah benar?")
   - Error Handling: input tidak dikenal akan mendapat fallback prompt
     perbaikan ("Maaf, saya tidak memahami pesanan Anda...")

4. Natural Language Generation (NLG)
   - Template-based response generation
   - Variasi respons acak untuk menghindari kebosanan

CONTOH PERCAKAPAN
-----------------
User  : Halo
Bot   : Halo! Selamat datang di Kopiku Cafe. Ada yang bisa saya bantu?

User  : Menu apa saja yang tersedia?
Bot   : Berikut menu yang tersedia...
        (menampilkan daftar menu lengkap)

User  : Saya mau pesan nasi goreng
Bot   : Untuk berapa porsi?

User  : 2 porsi
Bot   : Jadi, Anda memesan 2 Nasi Goreng, apakah benar? (Ya/Tidak)

User  : Ya
Bot   : Pesanan berhasil! 2 Nasi Goreng sedang diproses.
        Total: Rp70,000
        Terima kasih sudah memesan di Kopiku Cafe.

================================================================
  Copyright 2026 - Tugas Akhir PNL T19203
================================================================
