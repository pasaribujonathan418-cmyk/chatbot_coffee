"""
chatbot_core.py
---------------
Implementasi arsitektur Dialogue System standar:
    NLU (Natural Language Understanding) -> Dialogue Manager -> NLG (Natural Language Generation)

Menggunakan pendekatan Frame-based dialogue control dengan explicit confirmation strategy.
"""

import json
import re
import random
import os
from pathlib import Path

# ML-based intent classifier (opsional — fallback ke rule-based jika tidak tersedia)
try:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False


# ============================================================================
# 1. MENU LOADER
# Memuat data menu dan konfigurasi dari file JSON eksternal
# ============================================================================
class MenuLoader:
    """Memuat dan menyediakan akses ke data menu, kategori, dan trigger intent."""

    def __init__(self, filepath="menu_data.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.nama_kafe = self.data["_metadata"]["nama_kafe"]
        self.kategori = self.data["kategori"]
        self.ukuran = self.data["ukuran"]
        self.intents = self.data["trigger_intents"]
        self.disfluencies = self.data["disfluencies"]

    def get_all_items(self):
        """Mengembalikan dictionary {nama_item: harga} dari semua kategori."""
        items = {}
        for kat in self.kategori.values():
            items.update(kat["items"])
        return items

    def get_items_by_category(self, category):
        """Mengembalikan items berdasarkan kategori ('makanan' atau 'minuman')."""
        if category in self.kategori:
            return self.kategori[category]["items"]
        return {}

    def get_price(self, item_name):
        """Mengembalikan harga item tertentu, atau None jika tidak ditemukan."""
        items = self.get_all_items()
        return items.get(item_name.lower())

    def find_item(self, keyword):
        """
        Mencocokkan keyword parsial dengan nama item di menu.
        Mengembalikan nama item yang cocok atau None.
        - Minimal 3 karakter untuk partial match (hindari false positive)
        - Menggunakan word boundary agar "ya" tidak cocok dengan "goreng"
        """
        keyword = keyword.lower().strip()
        if len(keyword) < 3:
            return None

        items = self.get_all_items()

        # Coba cocokkan persis dulu
        if keyword in items:
            return keyword

        # Cari berdasarkan word boundary (kata utuh)
        for name in items:
            if re.search(r"\b" + re.escape(keyword) + r"\b", name):
                return name

        return None

    def get_recommendations(self):
        """Mengembalikan string rekomendasi item populer."""
        rekomendasi = [
            ("Nasi Goreng Spesial", 35000, "makanan"),
            ("Cappuccino", 25000, "minuman"),
            ("Pizza Margherita", 55000, "makanan"),
            ("Matcha Latte", 32000, "minuman"),
            ("Chicken Steak", 50000, "makanan"),
            ("Milkshake Coklat", 35000, "minuman"),
        ]
        lines = []
        for nama, harga, kat in rekomendasi:
            lines.append(f"  - {nama} ({kat}) Rp{harga:,}")
        return "\n".join(lines)

    def format_menu_by_category(self, category):
        """Mengembalikan string daftar menu untuk kategori tertentu."""
        items = self.get_items_by_category(category)
        if not items:
            return "Kategori tidak ditemukan."
        lines = [f"--- {category.upper()} ---"]
        for name, price in items.items():
            lines.append(f"  - {name.title()} : Rp{price:,}")
        return "\n".join(lines)

    def format_full_menu(self):
        """Mengembalikan string daftar menu lengkap."""
        parts = []
        for cat_name in self.kategori:
            parts.append(self.format_menu_by_category(cat_name))
        return "\n\n".join(parts)


# ============================================================================
# 2. NATURAL LANGUAGE UNDERSTANDING (NLU)
# Menggunakan Regex dan pencocokan kata kunci untuk:
#   - Mengenali Intent (tujuan ucapan)
#   - Mengekstrak Entities/Slots (nama item, ukuran, kuantitas, kategori)
# ============================================================================
class NLU:
    """
    Natural Language Understanding berbasis regex & keyword matching.
    Output: dictionary berisi intent dan entity yang berhasil diekstrak.
    """

    def __init__(self, menu_loader):
        self.menu = menu_loader

        # ML-based intent classifier (opsional)
        self.ml_classifier = MLIntentClassifier()

        # Regex patterns untuk ekstraksi
        self.pattern_kuantitas = re.compile(r"(\d+)\s*(porsi|gelas|cangkir|buah|pcs|pc|buah|item|)")
        self.pattern_ukuran = re.compile(
            r"\b(kecil|small|regular|sedang|medium|besar|large)\b", re.IGNORECASE
        )
        self.pattern_kategori = re.compile(
            r"\b(makanan|makan|makana|maknan|mkanan|makanann|minuman|minum|minuma|mnuman|food|drink)\b", re.IGNORECASE
        )
        self.pattern_harga = re.compile(
            r"\b(?:harga|price|biaya|cost|berapa)\b", re.IGNORECASE
        )
        self.pattern_murah = re.compile(
            r"\b(paling )?murah\b|\b(?:hemat|ekonomis|irit)\b|termurah", re.IGNORECASE
        )
        self.pattern_mahal = re.compile(
            r"\b(?:mahal|mewah|premium)\b|termahal", re.IGNORECASE
        )
        self.pattern_dingin = re.compile(
            r"\b(dingin|hujan|gerimis|adem)\b", re.IGNORECASE
        )
        self.pattern_ngantuk = re.compile(
            r"\b(ngantuk|mengantuk|capek|lelah|letih)\b", re.IGNORECASE
        )
        self.pattern_manis = re.compile(
            r"\b(manis|minuman manis|sweet)\b", re.IGNORECASE
        )
        self.pattern_lapar = re.compile(
            r"\b(lapar|kenyang|laper|perut kosong)\b", re.IGNORECASE
        )
        self.pattern_nongkrong = re.compile(
            r"\b(nongkrong|ngobrol|bersantai|santai|hangout|duduk)\b", re.IGNORECASE
        )
        self.pattern_wajib = re.compile(
            r"\b(pertama kali|pertama|wajib dicoba|wajib|harus dicoba|cobain|recommended)\b", re.IGNORECASE
        )
        self.pattern_pedas = re.compile(
            r"\b(pedas|pedes|spicy|paling pedas)\b", re.IGNORECASE
        )
        self.pattern_anak = re.compile(
            r"\b(anak[- ]?anak|kids|untuk anak|buat anak)\b", re.IGNORECASE
        )
        self.pattern_no_kopi = re.compile(
            r"\btidak\s+suka\s+kopi\b|\bbukan\s+peminum\s+kopi\b|\bnggak\s+suka\s+kopi\b|\bgak\s+suka\s+kopi\b", re.IGNORECASE
        )
        self.pattern_hangat = re.compile(
            r"\b(hangat|panas|terik|gerah)\b", re.IGNORECASE
        )
        self.pattern_populer = re.compile(
            r"\b(laris|best seller|populer|banyak dibeli|paling banyak|paling laris|laku|paling laku)\b",
            re.IGNORECASE,
        )
        self.pattern_favorit = re.compile(
            r"\b(favorit|kesukaan|kegemaran|pilihan pelanggan|andalan)\b",
            re.IGNORECASE,
        )
        self.pattern_budget = re.compile(
            r"\b(budget|duit|uang|modal|dana|dibawah|kurang dari|paket)\b|^\d{4,}\b|di bawah", re.IGNORECASE
        )
        self.pattern_angka = re.compile(r"\b(\d+)\b")

    def bersihkan_input(self, text):
        """Membersihkan input dari disfluencies (filler words) dan whitespace berlebih."""
        text = text.lower().strip()
        # Hapus disfluencies
        for dis in self.menu.disfluencies:
            text = re.sub(r"\b" + re.escape(dis) + r"\b", "", text)
        # Normalisasi spasi
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _kata_dalam_teks(kata, teks):
        """Cek apakah kata muncul dalam teks.
        Kata >=5 karakter pakai prefix match (biar 'rekomendasi' cocok 'rekomendasinya').
        Kata <5 karakter pakai strict word boundary."""
        if len(kata) >= 5:
            return bool(re.search(r"\b" + re.escape(kata), teks))
        return bool(re.search(r"\b" + re.escape(kata) + r"\b", teks))

    def _cocok_intent(self, text, intent_name):
        """Cek apakah text mengandung salah satu kata kunci dari intent tertentu."""
        return any(
            self._kata_dalam_teks(kw, text)
            for kw in self.menu.intents[intent_name]["kata_kunci"]
        )

    def kenali_intent(self, text):
        """
        Mengenali intent dari input user.
        Prioritas:
        1. ML-based classifier (jika model tersedia & confidence >= threshold)
        2. Rule-based fallback (keyword + regex matching)

        Mengembalikan string nama intent.
        """
        text_lower = text.lower()

        # Budget Inquiry — prioritas paling tinggi, spesifik
        if self.pattern_budget.search(text_lower):
            return "budget_inquiry"

        # === PRIORITAS 1: Rule-based OVERRIDES (pola spesifik) ===
        # Pola ini sangat spesifik, harus menang atas ML classifier

        # Override: deteksi pola "batalkan/dibatalkan" → tolak
        if re.search(r"\b(batalkan|dibatalkan|batal|urutkan|urungkan)\b", text_lower):
            return "tolak"

        # Override: "laris/populer/best seller" → rekomendasi
        if self.pattern_populer.search(text_lower):
            return "rekomendasi"

        # Override: "favorit/kesukaan/andalan" → rekomendasi
        if self.pattern_favorit.search(text_lower):
            return "rekomendasi"

        # Override: "murah/termurah/mahal/termahal/paling murah" → rekomendasi
        if self.pattern_murah.search(text_lower) or self.pattern_mahal.search(text_lower):
            return "rekomendasi"

        # Override: pola cuaca/mood → rekomendasi (kecuali ada kata kunci menu)
        if (self.pattern_hangat.search(text_lower) or self.pattern_dingin.search(text_lower)):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "ngantuk/capek/lelah" → rekomendasi
        if self.pattern_ngantuk.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "lapar/kenyang/laper" → rekomendasi
        if self.pattern_lapar.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "manis" → rekomendasi (kecuali ada kata kunci menu tegas)
        if self.pattern_manis.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "tidak suka kopi" → rekomendasi
        if self.pattern_no_kopi.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "pedas" → rekomendasi
        if self.pattern_pedas.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "anak-anak/kids" → rekomendasi
        if self.pattern_anak.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "nongkrong/santai/ngobrol" → rekomendasi
        if self.pattern_nongkrong.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # Override: "pertama kali/wajib dicoba" → rekomendasi
        if self.pattern_wajib.search(text_lower):
            if not self._cocok_intent(text_lower, "cek_menu"):
                return "rekomendasi"

        # === PRIORITAS 2: ML Classifier (untuk input ambigu) ===
        if self.ml_classifier.available:
            ml_pred = self.ml_classifier.predict(text)
            if ml_pred and ml_pred != "tidak_dikenali":
                return ml_pred

        # === PRIORITAS 3: Rule-based fallback ===
        # Urutan pengecekan penting: yang lebih spesifik didahulukan

        if self._cocok_intent(text_lower, "keluar"):
            # "tutup jam berapa" bukan keluar tapi bantuan
            if re.search(r"\btutup\s+(jam\s+)?berapa\b", text_lower):
                return "bantuan"
            return "keluar"

        if self._cocok_intent(text_lower, "terima_kasih"):
            return "terima_kasih"

        # Tolak dengan hati-hati: hindari false positive "tidak suka", "tidak pedas", "tanpa gula"
        if self._cocok_intent(text_lower, "tolak"):
            tolak_teks = text_lower
            if re.search(r"\btidak\s+(suka|mau|pedas|manis|kopi|pake|pakai|ada)\b", tolak_teks):
                pass
            elif re.search(r"\b(tanpa|nggak)\s+(gula|pedas|kopi|susu|kafein)\b", tolak_teks):
                pass
            elif re.search(r"\bgak\s+(jadi|mau|suka)\b", tolak_teks):
                pass
            elif re.search(r"\b(tidak|nggak|gak)\s*$", tolak_teks):
                return "tolak"
            elif re.search(r"\b(bukan|batal|batalkan|salah|batalin|cancel|urutkan)\b", tolak_teks):
                return "tolak"
            elif re.search(r"\b(tidak jadi|nggak jadi)\b", tolak_teks):
                return "tolak"

        if self._cocok_intent(text_lower, "konfirmasi"):
            return "konfirmasi"

        # Rekomendasi (keyword) diperiksa sebelum cek_menu
        if self._cocok_intent(text_lower, "rekomendasi"):
            return "rekomendasi"

        # Bantuan diperiksa sebelum cek_menu agar "buka jam", "wifi", "qris" tidak ketimpa "ada"
        if self._cocok_intent(text_lower, "bantuan"):
            return "bantuan"

        if self._cocok_intent(text_lower, "cek_menu"):
            return "cek_menu"

        # Intent: Cek Harga (harus sebelum pesan, karena bisa mengandung nama item)
        if self.pattern_harga.search(text_lower):
            return "cek_harga"

        # Intent: Tanya Item — "kalau/kalo [item]?" berarti nanya ketersediaan
        if re.search(r"\b(kalau|kalo)\b", text_lower) and self.ekstrak_item(text):
            return "cek_harga"

        # Intent: Inquiry Item — teks pendek yang hanya menyebut nama item
        extracted = self.ekstrak_item(text)
        if extracted and not self._cocok_intent(text_lower, "pesan"):
            kata = text_lower.strip().split()
            if len(kata) <= 3:
                return "cek_menu"

        # Intent: Pesan (Order) — jangan trigger jika "pesan apa" (pertanyaan)
        if (self._cocok_intent(text_lower, "pesan") or extracted) and not re.search(r"\bpesan\s+(apa|dong|kak|ya|nih)\b", text_lower):
            return "pesan"

        if self._cocok_intent(text_lower, "salam"):
            return "salam"

        return "tidak_dikenali"

    def ekstrak_item(self, text):
        """
        Mengekstrak nama item dari input user.
        Mencari kecocokan parsial dengan daftar menu.
        Mengembalikan nama item (str) atau None.
        """
        text_lower = text.lower()

        # Coba cocokkan setiap item di menu
        all_items = self.menu.get_all_items()
        for item_name in all_items:
            if item_name in text_lower:
                return item_name

        # Jika tidak cocok langsung, coba kata per kata
        words = text_lower.split()
        for word in words:
            found = self.menu.find_item(word)
            if found:
                return found

        return None

    def ekstrak_ukuran(self, text):
        """
        Mengekstrak ukuran (size) dari input user.
        Mengembalikan string ukuran atau None.
        """
        match = self.pattern_ukuran.search(text)
        if match:
            return match.group(1).lower()
        return None

    def ekstrak_kuantitas(self, text):
        """
        Mengekstrak kuantitas (jumlah) dari input user.
        Mengembalikan integer atau None.
        """
        match = self.pattern_kuantitas.search(text)
        if match:
            return int(match.group(1))

        # Fallback: cari angka standalone
        match = self.pattern_angka.search(text)
        if match:
            return int(match.group(1))
        return None

    def ekstrak_kategori(self, text):
        """
        Mengekstrak kategori (makanan/minuman) dari input user.
        Mengembalikan string kategori, atau None.
        Support typo seperti 'makana' → makanan, 'minuma' → minuman.
        """
        match = self.pattern_kategori.search(text)
        if match:
            raw = match.group(1).lower()
            if raw in ("makan", "food", "makana", "maknan", "mkanan", "makanann"):
                return "makanan"
            elif raw in ("minum", "drink", "minuma", "mnuman"):
                return "minuman"
            return raw
        return None

    def ekstrak_kategori_list(self, text):
        """Mengembalikan list kategori yang disebut dalam teks."""
        result = []
        if re.search(r"\b(makanan|makan|makana|maknan|mkanan|food)\b", text):
            result.append("makanan")
        if re.search(r"\b(minuman|minum|minuma|mnuman|drink)\b", text):
            result.append("minuman")
        return result

    def ekstrak_rekomendasi_filter(self, text):
        """
        Mendeteksi filter rekomendasi berdasarkan kata kunci.
        Mengembalikan string filter atau None.
        """
        if self.pattern_murah.search(text):
            return "murah"
        if self.pattern_mahal.search(text):
            return "mahal"
        if self.pattern_populer.search(text):
            return "populer"
        if self.pattern_favorit.search(text):
            return "favorit"
        if self.pattern_dingin.search(text):
            return "dingin"
        if self.pattern_hangat.search(text):
            return "hangat"
        if self.pattern_ngantuk.search(text):
            return "ngantuk"
        if self.pattern_lapar.search(text):
            return "lapar"
        if self.pattern_nongkrong.search(text):
            return "nongkrong"
        if self.pattern_wajib.search(text):
            return "wajib"
        if self.pattern_manis.search(text):
            return "manis"
        if self.pattern_pedas.search(text):
            return "pedas"
        if self.pattern_anak.search(text):
            return "anak"
        if self.pattern_no_kopi.search(text):
            return "no_kopi"
        if self.pattern_kategori.search(text):
            return self.ekstrak_kategori(text)
        return None

    def ekstrak_budget(self, text):
        """
        Mengekstrak nominal budget dari teks user.
        Handle format: Rp50.000, 50000, 50rb, 50 ribu, Rp 50.000
        Mengembalikan integer atau None.
        """
        # Pola: Rp50.000 atau Rp 50.000
        m = re.search(r"[Rr][Pp]\s?([\d.]+)", text)
        if m:
            return int(m.group(1).replace(".", ""))

        # Pola: 50rb / 50 ribu
        m = re.search(r"\b(\d{1,3})\s?(rb|ribu)\b", text)
        if m:
            return int(m.group(1)) * 1000

        # Pola: angka standalone >= 4 digit (kemungkinan nominal)
        m = re.search(r"\b(\d{4,})\b", text)
        if m:
            return int(m.group(1))

        return None

    def proses(self, text):
        text_bersih = self.bersihkan_input(text)
        intent = self.kenali_intent(text_bersih)

        # Override: jika tidak dikenal tapi mengandung kata kategori-asing, anggap cek_menu
        if intent == "tidak_dikenali":
            for c in ["snack", "cemilan", "camilan", "jajanan", "dessert", "pencuci mulut", "appetizer", "pembuka", "roti", "pastry"]:
                if re.search(r"\b" + re.escape(c) + r"\b", text_bersih):
                    intent = "cek_menu"
                    break

        kategori_list = self.ekstrak_kategori_list(text_bersih)
        entities = {
            "item": self.ekstrak_item(text_bersih),
            "ukuran": self.ekstrak_ukuran(text_bersih),
            "kuantitas": self.ekstrak_kuantitas(text_bersih),
            "kategori": self.ekstrak_kategori(text_bersih),
            "kategori_list": kategori_list,
            "rekomendasi_filter": self.ekstrak_rekomendasi_filter(text_bersih),
            "budget": self.ekstrak_budget(text_bersih),
        }

        return {"intent": intent, "entities": entities, "text_bersih": text_bersih}


# ============================================================================
# 3. FRAME (Struktur Data Dialog)
# Menyimpan state percakapan dalam bentuk slot-value pairs.
# Frame = representasi semantic dari informasi yang sudah terkumpul.
# ============================================================================
class Frame:
    """
    Frame menyimpan data sementara pesanan user.
    Slot akan terisi secara bertahap selama dialog berlangsung.

    Slot yang tersedia:
      - intent      : intent terakhir yang dikenali
      - kategori    : kategori item (makanan/minuman)
      - item        : nama item yang dipesan
      - ukuran      : ukuran (kecil/regular/besar)
      - kuantitas   : jumlah item
      - harga_total : hasil kalkulasi harga
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Mengosongkan semua slot (kembali ke state awal)."""
        self.intent = None
        self.kategori = None
        self.item = None
        self.ukuran = None
        self.kuantitas = None
        self.harga_total = 0

    def is_siap_diproses(self):
        """
        Mengecek apakah semua slot wajib sudah terisi.
        Slot wajib: item dan kuantitas.
        """
        return self.item is not None and self.kuantitas is not None

    def __str__(self):
        """Representasi string frame untuk debugging."""
        return (
            f"Frame(intent={self.intent}, kategori={self.kategori}, "
            f"item={self.item}, ukuran={self.ukuran}, "
            f"kuantitas={self.kuantitas}, total={self.harga_total})"
        )


# ============================================================================
# 4. FRAME MANAGER (Dialogue Manager)
# Mengelola state dialog: memperbarui frame berdasarkan input NLU,
# menentukan aksi dialog selanjutnya (ask, confirm, process, dll).
# ============================================================================
class FrameManager:
    """
    Dialogue Manager berbasis frame.
    Mengatur transisi state dialog dan menentukan aksi apa yang perlu dilakukan.

    States (FRAME_STATE):
      - INIT            : awal dialog, menunggu input
      - ORDERING        : sedang memproses pesanan, mengisi slot
      - NEED_CONFIRM    : semua slot terisi, menunggu konfirmasi user
      - COMPLETED       : pesanan sudah dikonfirmasi dan diproses
      - EXIT            : user meminta keluar
    """

    FRAME_STATE_INIT = "INIT"
    FRAME_STATE_ORDERING = "ORDERING"
    FRAME_STATE_NEED_CONFIRM = "NEED_CONFIRM"
    FRAME_STATE_COMPLETED = "COMPLETED"
    FRAME_STATE_EXIT = "EXIT"

    def __init__(self, menu_loader):
        self.menu = menu_loader
        self.frame = Frame()
        self.state = self.FRAME_STATE_INIT
        self.riwayat_pesanan = []  # menyimpan pesanan yang sudah selesai

    def reset(self):
        """Reset dialog ke state awal."""
        self.frame.reset()
        self.state = self.FRAME_STATE_INIT

    def update_frame(self, nlu_result):
        """
        Memperbarui frame berdasarkan hasil NLU.

        Args:
            nlu_result: output dari NLU.proses() -> dict

        Returns:
            dict berisi aksi dialog yang harus dilakukan:
            {
                "aksi": "ask_item" | "ask_quantity" | "ask_size" |
                        "ask_confirm" | "process_order" | "show_menu" |
                        "show_recommendations" | "show_price" | "goodbye" |
                        "help" | "greeting" | "thanks" | "unrecognized",
                "frame_sekarang": string representasi frame,
                "pesanan_baru": True jika ada pesanan baru selesai
            }
        """
        intent = nlu_result["intent"]
        entities = nlu_result["entities"]
        text = nlu_result["text_bersih"]

        # --- Tangani intent khusus yang tidak terkait pesanan ---

        if intent == "keluar":
            self.state = self.FRAME_STATE_EXIT
            return {"aksi": "goodbye", "frame_sekarang": str(self.frame)}

        if intent == "terima_kasih":
            return {"aksi": "thanks", "frame_sekarang": str(self.frame)}

        if intent == "salam":
            return {"aksi": "greeting", "text_bersih": text, "frame_sekarang": str(self.frame)}

        if intent == "cek_menu":
            # Jika user menyebut item spesifik + "ada", cek ketersediaan
            if entities["item"]:
                harga = self.menu.get_price(entities["item"])
                if harga:
                    return {
                        "aksi": "check_availability",
                        "item": entities["item"],
                        "harga": harga,
                        "frame_sekarang": str(self.frame),
                    }
            # Jika user menyebut kategori, filter menu
            if entities["kategori"]:
                return {
                    "aksi": "show_menu_by_category",
                    "kategori": entities["kategori"],
                    "filter": entities.get("rekomendasi_filter"),
                    "text_bersih": text,
                    "frame_sekarang": str(self.frame),
                }
            # Jika user menyebut kata yang mirip kategori tapi tidak dikenal
            # Tawarkan alternatif yang relevan
            unknown_cats = {
                "snack": ("camilan", "Kentang Goreng, Salad Buah, Sandwich Tuna"),
                "cemilan": ("camilan", "Kentang Goreng, Salad Buah, Sandwich Tuna"),
                "camilan": ("camilan", "Kentang Goreng, Salad Buah, Sandwich Tuna"),
                "jajanan": ("jajanan", "Kentang Goreng, Salad Buah"),
                "dessert": ("dessert", "Milkshake Coklat, Salad Buah"),
                "pencuci mulut": ("pencuci mulut", "Milkshake Coklat, Salad Buah"),
                "appetizer": ("appetizer", "Kentang Goreng, Salad Buah"),
                "pembuka": ("pembuka", "Kentang Goreng, Salad Buah"),
                "roti": ("roti", "Sandwich Tuna (roti) sebagai alternatif"),
                "pastry": ("pastry", "Tidak ada pastry, tapi ada Kentang Goreng atau Sandwich Tuna"),
            }
            matched_cat = None
            for c in unknown_cats:
                if re.search(r"\b" + re.escape(c) + r"\b", text):
                    matched_cat = c
                    break
            if matched_cat:
                label, alternatif = unknown_cats[matched_cat]
                return {
                    "aksi": "unrecognized",
                    "message": f"Maaf, kami tidak memiliki menu kategori '{label}'. Sebagai alternatif, coba: {alternatif}. Atau ketik 'menu' untuk lihat semua yang tersedia."
                }
            return {"aksi": "show_menu", "frame_sekarang": str(self.frame)}

        if intent == "rekomendasi":
            return {
                "aksi": "show_recommendations",
                "kategori": entities["kategori"],
                "kategori_list": entities.get("kategori_list", []),
                "filter": entities.get("rekomendasi_filter"),
                "frame_sekarang": str(self.frame),
            }

        if intent == "budget_inquiry":
            budget = entities.get("budget")
            return {
                "aksi": "budget_recommendation",
                "budget": budget,
                "kategori": entities["kategori"],
                "kategori_list": entities.get("kategori_list", []),
                "frame_sekarang": str(self.frame),
                "text_bersih": text,
            }

        if intent == "bantuan":
            return {"aksi": "help", "frame_sekarang": str(self.frame)}

        if intent == "cek_harga":
            item = entities["item"]
            if item:
                harga = self.menu.get_price(item)
                if harga:
                    return {
                        "aksi": "show_price",
                        "item": item,
                        "harga": harga,
                        "frame_sekarang": str(self.frame),
                    }
            return {"aksi": "item_not_found", "frame_sekarang": str(self.frame)}

        # --- Intent: KONFIRMASI ---
        # Cek konfirmasi SEBELUM masuk ke mode ORDERING
        if intent == "konfirmasi" and self.state == self.FRAME_STATE_NEED_CONFIRM:
            return self._proses_pesanan()

        # --- Intent: TOLAK ---
        # User menolak/membatalkan, reset frame
        if intent == "tolak":
            self.frame.reset()
            self.state = self.FRAME_STATE_INIT
            return self._build_aksi("order_cancelled")

        # --- Intent: TIDAK DIKENALI ---
        # Input tidak dikenal: gunakan fallback error handling
        if intent == "tidak_dikenali" and self.state == self.FRAME_STATE_INIT:
            return self._build_aksi("unrecognized")

        # --- Intent: PESAN (Order) ---
        # Masuk ke mode ORDERING
        self.state = self.FRAME_STATE_ORDERING

        # Isi slot dari entities yang baru diekstrak
        if entities["item"]:
            if self.frame.item != entities["item"]:
                self.frame.item = entities["item"]

            # Tentukan kategori item
            for kat_name, kat_data in self.menu.kategori.items():
                if entities["item"] in kat_data["items"]:
                    self.frame.kategori = kat_name
                    break

        if entities["kuantitas"]:
            self.frame.kuantitas = entities["kuantitas"]

        if entities["ukuran"]:
            self.frame.ukuran = entities["ukuran"]

        # --- Tentukan aksi berdasarkan kelengkapan frame ---
        if self.frame.is_siap_diproses():
            self.state = self.FRAME_STATE_NEED_CONFIRM
            return self._build_aksi("ask_confirm")
        else:
            if self.frame.item is None:
                return self._build_aksi("ask_item")
            elif self.frame.kuantitas is None:
                return self._build_aksi("ask_quantity")
            else:
                self.state = self.FRAME_STATE_NEED_CONFIRM
                return self._build_aksi("ask_confirm")

        # Fallback: jika intent tidak dikenal
        return self._build_aksi("unrecognized")

    def _build_aksi(self, aksi):
        """Helper untuk membangun dictionary aksi dengan data frame terkini."""
        return {
            "aksi": aksi,
            "frame_sekarang": str(self.frame),
            "item": self.frame.item,
            "kuantitas": self.frame.kuantitas,
            "ukuran": self.frame.ukuran,
            "harga_total": self.frame.harga_total,
        }

    def _proses_pesanan(self):
        """Memproses pesanan yang sudah dikonfirmasi dan menghitung total."""
        harga_item = self.menu.get_price(self.frame.item) or 0

        # Hitung harga berdasarkan ukuran (jika ada)
        multiplier = 1.0
        if self.frame.ukuran:
            # Kecil = -10%, Regular = normal, Besar = +20%
            if self.frame.ukuran in ("kecil", "small"):
                multiplier = 0.9
            elif self.frame.ukuran in ("besar", "large"):
                multiplier = 1.2

        self.frame.harga_total = int(harga_item * self.frame.kuantitas * multiplier)

        # Simpan ke riwayat
        self.riwayat_pesanan.append({
            "item": self.frame.item,
            "kuantitas": self.frame.kuantitas,
            "ukuran": self.frame.ukuran,
            "total": self.frame.harga_total,
        })

        aksi_dict = self._build_aksi("process_order")
        self.state = self.FRAME_STATE_COMPLETED
        self.frame.reset()
        return aksi_dict


# ============================================================================
# 1.5. ML INTENT CLASSIFIER (Opsional)
# Menggunakan TF-IDF + Logistic Regression jika model tersedia.
# Fallback ke rule-based jika model tidak ada atau confidence rendah.
# ============================================================================
class MLIntentClassifier:
    """
    Classifier intent berbasis ML (TF-IDF + Logistic Regression).
    Otomatis fallback ke None jika model tidak ditemukan.
    Confidence threshold: predictions di bawah threshold dianggap tidak_dikenali.
    """

    def __init__(self, model_path="intent_model.pkl", vectorizer_path="intent_vectorizer.pkl", threshold=0.45):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.threshold = threshold
        self.model = None
        self.vectorizer = None
        self.available = False
        self._load()

    def _load(self):
        """Memuat model dan vectorizer dari disk."""
        if not ML_AVAILABLE:
            return
        if not os.path.exists(self.model_path) or not os.path.exists(self.vectorizer_path):
            return
        try:
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            self.available = True
        except Exception:
            self.available = False

    def predict(self, text):
        """
        Memprediksi intent dari teks.
        Mengembalikan nama intent (str) jika confidence >= threshold,
        atau "tidak_dikenali" jika di bawah threshold.
        """
        if not self.available:
            return None
        text_clean = text.lower().strip()
        X = self.vectorizer.transform([text_clean])
        probabilities = self.model.predict_proba(X)
        max_prob = probabilities.max()
        if max_prob < self.threshold:
            return "tidak_dikenali"
        return self.model.classes_[probabilities.argmax()]


# ============================================================================
# 2. NATURAL LANGUAGE UNDERSTANDING (NLU)
# ============================================================================
class NLG:
    """
    Natural Language Generation: mengubah aksi dialog menjadi teks respons.
    Menggunakan template-based generation dengan variasi untuk menghindari
    respons yang monoton.
    """

    def __init__(self, menu_loader):
        self.menu = menu_loader
        self.salam_variasi = self.menu.intents["salam"]["response_template"]

    def generate(self, aksi_dialog):
        """
        Menghasilkan teks respons berdasarkan aksi dialog.

        Args:
            aksi_dialog: dictionary dari FrameManager.update_frame()

        Returns:
            string teks respons
        """
        aksi = aksi_dialog.get("aksi", "unrecognized")

        # Dictionary of handler methods
        handler_map = {
            "greeting": self._respon_salam,
            "show_menu": self._respon_menu,
            "show_menu_by_category": self._respon_menu_kategori,
            "show_recommendations": self._respon_rekomendasi,
            "show_price": self._respon_harga,
            "check_availability": self._respon_cek_tersedia,
            "budget_recommendation": self._respon_budget,
            "help": self._respon_bantuan,
            "thanks": self._respon_terima_kasih,
            "goodbye": self._respon_selesai,
            "ask_item": self._respon_tanya_item,
            "ask_quantity": self._respon_tanya_kuantitas,
            "ask_confirm": self._respon_minta_konfirmasi,
            "process_order": self._respon_pesanan_berhasil,
            "order_cancelled": self._respon_pesanan_dibatalkan,
            "item_not_found": self._respon_item_tidak_ditemukan,
            "unrecognized": self._respon_tidak_dikenali,
        }

        handler = handler_map.get(aksi, self._respon_tidak_dikenali)
        return handler(aksi_dialog)

    def _respon_salam(self, aksi):
        """Menyapa user dengan variasi termasuk small talk.
        Otomatis membalas sesuai sapaan yang diinput user."""
        teks = aksi.get("text_bersih", "").lower()
        if not teks:
            teks = ""

        # Cek apakah ada kata "kabar" atau "apa kabar" → respon small talk
        if re.search(r"\b(kabar|apa kabar)\b", teks):
            return random.choice([
                "Kabar baik! Ada yang bisa saya bantu hari ini?",
                "Sehat! Terima kasih sudah bertanya. Ada yang bisa saya bantu?",
                "Baik banget! Mau pesan atau lihat menu dulu?",
            ])

        # Cek sapaan berdasarkan waktu, balas sesuai input user
        if re.search(r"\b(pagi|selamat pagi|met pagi)\b", teks):
            balasan = [
                "Selamat pagi! Ada yang bisa saya bantu?",
                "Pagi! Selamat datang di Kopiku Cafe, mau pesan apa?",
                "Selamat pagi! Semoga harimu menyenangkan. Ada yang bisa dibantu?",
            ]
            return random.choice(balasan)

        if re.search(r"\b(siang|selamat siang|met siang)\b", teks):
            balasan = [
                "Selamat siang! Ada yang bisa saya bantu?",
                "Siang! Mau pesan atau lihat menu dulu?",
                "Selamat siang! Silakan dilihat-lihat menu kami.",
            ]
            return random.choice(balasan)

        if re.search(r"\b(sore|selamat sore|met sore)\b", teks):
            balasan = [
                "Selamat sore! Ada yang bisa saya bantu?",
                "Sore! Mau pesan apa hari ini?",
                "Selamat sore! Silakan lihat menu kami.",
            ]
            return random.choice(balasan)

        if re.search(r"\b(malam|selamat malam|met malam)\b", teks):
            balasan = [
                "Selamat malam! Ada yang bisa saya bantu?",
                "Malam! Mau pesan minuman hangat?",
                "Selamat malam! Silakan pesan menu favoritmu.",
            ]
            return random.choice(balasan)

        # Sapaan agama
        if re.search(r"\b(assalamualaikum|assalamu\'alaikum|shalom)\b", teks):
            balasan = [
                "Waalaikumsalam! Selamat datang di Kopiku Cafe. Ada yang bisa dibantu?",
                "Waalaikumsalam! Silakan lihat menu atau pesan langsung!",
            ]
            return random.choice(balasan)

        # Sapaan umum (halo, hai, hi, dll) — echo the greeting back naturally
        sapaan = ""
        for s in ["halo", "hai", "hey", "hi", "helo"]:
            if re.search(r"\b" + s + r"\b", teks):
                sapaan = s.capitalize()
                break
        if not sapaan:
            sapaan = "Halo"

        # Cek panggilan santai (bro, kak, mas, dll)
        panggilan = ""
        for p in ["broo", "bro", "brother", "kak", "gan", "sis", "mas", "mbak"]:
            if re.search(r"\b" + re.escape(p) + r"\b", teks):
                panggilan = p
                break

        # Bangun respon
        if panggilan:
            if random.random() < 0.5:
                return f"{sapaan} {panggilan}! Ada yang bisa dibantu?"
            else:
                return f"{sapaan} {panggilan}! Mau pesan atau lihat menu dulu?"
        else:
            # Cek apakah user mengucapkan "selamat datang" → balas dengan welcome
            if re.search(r"\bselamat datang\b", teks):
                return random.choice([
                    "Selamat datang! Ada yang bisa saya bantu?",
                    "Selamat datang di Kopiku Cafe! Silakan lihat menu kami.",
                ])
            return random.choice(self.salam_variasi)

    def _respon_menu(self, _):
        """Menampilkan daftar menu lengkap."""
        menu_text = self.menu.format_full_menu()
        return self.menu.intents["cek_menu"]["response_template"].format(
            menu_list=menu_text
        )

    def _respon_menu_kategori(self, aksi):
        """Menampilkan menu berdasarkan kategori tertentu."""
        kategori = aksi.get("kategori")
        if not kategori or kategori not in self.menu.kategori:
            return f"Tidak ada kategori '{kategori}' di menu kami. Ketik 'menu' untuk lihat semua yang tersedia."

        # Filter "panas/hangat" untuk minuman → tampilkan minuman panas saja
        filter_type = aksi.get("filter")
        text = aksi.get("text_bersih", "")
        if re.search(r"\btanpa\s+gula\b|\b(tidak|nggak|gak)\s+manis\b", text) and kategori == "minuman":
            no_sugar_items = ["kopi hitam", "air mineral", "teh tarik", "cafe latte"]
            items = self.menu.get_items_by_category(kategori)
            filtered = {n: p for n, p in items.items() if n in no_sugar_items}
            lines = [f"--- {kategori.upper()} (TANPA GULA) ---"]
            for name, price in filtered.items():
                lines.append(f"  - {name.title()} : Rp{price:,}")
            menu_text = "\n".join(lines)
        elif kategori == "minuman" and filter_type == "hangat":
            hot_items = ["kopi hitam", "cappuccino", "cafe latte", "matcha latte", "teh tarik"]
            items = self.menu.get_items_by_category(kategori)
            filtered = {n: p for n, p in items.items() if n in hot_items}
            if filtered:
                lines = [f"--- {kategori.upper()} (PANAS) ---"]
                for name, price in filtered.items():
                    lines.append(f"  - {name.title()} : Rp{price:,}")
                menu_text = "\n".join(lines)
            else:
                menu_text = self.menu.format_menu_by_category(kategori)
        elif kategori == "minuman" and filter_type == "dingin":
            cold_items = ["jus jeruk", "jus mangga", "milkshake coklat", "soft drink", "air mineral", "teh tarik"]
            items = self.menu.get_items_by_category(kategori)
            filtered = {n: p for n, p in items.items() if n in cold_items}
            lines = [f"--- {kategori.upper()} (DINGIN) ---"]
            for name, price in filtered.items():
                lines.append(f"  - {name.title()} : Rp{price:,}")
            menu_text = "\n".join(lines)
        elif filter_type == "manis" and kategori == "minuman":
            sweet_items = ["jus jeruk", "jus mangga", "milkshake coklat", "matcha latte", "cappuccino", "teh tarik", "soft drink"]
            items = self.menu.get_items_by_category(kategori)
            filtered = {n: p for n, p in items.items() if n in sweet_items}
            lines = [f"--- {kategori.upper()} (MANIS) ---"]
            for name, price in filtered.items():
                lines.append(f"  - {name.title()} : Rp{price:,}")
            menu_text = "\n".join(lines)
        elif filter_type == "pedas" and kategori == "makanan":
            spicy_items = ["nasi goreng spesial", "mie goreng jawa", "ayam goreng krispi", "sate ayam"]
            items = self.menu.get_items_by_category(kategori)
            filtered = {n: p for n, p in items.items() if n in spicy_items}
            lines = [f"--- {kategori.upper()} (PEDAS) ---"]
            for name, price in filtered.items():
                lines.append(f"  - {name.title()} : Rp{price:,}")
            menu_text = "\n".join(lines)
        elif filter_type == "anak":
            kid_items = ["kentang goreng", "salad buah", "jus jeruk", "jus mangga", "milkshake coklat", "soft drink", "air mineral", "pizza margherita"]
            items = self.menu.get_items_by_category(kategori) if kategori else self.menu.get_all_items()
            filtered = {n: p for n, p in items.items() if n in kid_items}
            label = kategori.upper() if kategori else "COCOK ANAK"
            lines = [f"--- {label} ---"]
            for name, price in filtered.items():
                lines.append(f"  - {name.title()} : Rp{price:,}")
            menu_text = "\n".join(lines)
        else:
            menu_text = self.menu.format_menu_by_category(kategori)

        return f"Berikut menu {kategori} yang tersedia:\n\n{menu_text}\n\nKetik 'pesan [nama]' untuk memesan!"

    def _respon_rekomendasi(self, aksi):
        """Memberikan rekomendasi menu dengan filter: kategori, harga, atau cuaca."""
        kategori = aksi.get("kategori")
        kategori_list = aksi.get("kategori_list", [])
        filter_type = aksi.get("filter")

        def _sorted_items(kat=None, reverse=False):
            items = []
            for kat_name, kat_data in self.menu.kategori.items():
                if kat and kat != kat_name:
                    continue
                for nama, harga in kat_data["items"].items():
                    items.append((nama.title(), harga, kat_name))
            items.sort(key=lambda x: x[1], reverse=reverse)
            return items

        # --- FILTER: termurah (category-aware) ---
        if filter_type == "murah":
            items = _sorted_items(kat=kategori)
            filtered = items[:4]
            label = f"untuk {kategori}" if kategori else "di Kopiku Cafe"
            lines = [f"Yang paling hemat {label}:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Murah meriah! Ada yang mau dipesan?")
            return "\n".join(lines)

        # --- FILTER: termahal (category-aware) ---
        if filter_type == "mahal":
            items = _sorted_items(kat=kategori, reverse=True)
            filtered = items[:4]
            label = f"untuk {kategori}" if kategori else "di Kopiku Cafe"
            lines = [f"Yang premium {label}:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Cocok buat yang pengen mewah-mewahan! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: populer / best seller / laris (category-aware) ---
        if filter_type == "populer":
            # Daftar item populer dari berbagai kategori
            populer_all = [
                ("Nasi Goreng Spesial", 35000, "makanan"),
                ("Cappuccino", 25000, "minuman"),
                ("Kentang Goreng", 20000, "makanan"),
                ("Matcha Latte", 32000, "minuman"),
                ("Sate Ayam", 40000, "makanan"),
                ("Teh Tarik", 18000, "minuman"),
                ("Mie Goreng Jawa", 28000, "makanan"),
                ("Milkshake Coklat", 35000, "minuman"),
            ]
            if kategori:
                filtered = [x for x in populer_all if x[2] == kategori]
            else:
                filtered = populer_all
            label = f"{kategori} " if kategori else ""
            lines = [f"Ini menu {label}yang paling laris di Kopiku Cafe!"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Paling laris manis! Mau ikutan pesan?")
            return "\n".join(lines)

        # --- FILTER: favorit / kesukaan (berbeda dengan best seller) ---
        if filter_type == "favorit":
            favorit_all = [
                ("Nasi Goreng Spesial", 35000, "makanan"),
                ("Matcha Latte", 32000, "minuman"),
                ("Chicken Steak", 50000, "makanan"),
                ("Milkshake Coklat", 35000, "minuman"),
                ("Sate Ayam", 40000, "makanan"),
                ("Cappuccino", 25000, "minuman"),
                ("Mie Goreng Jawa", 28000, "makanan"),
                ("Jus Mangga", 18000, "minuman"),
            ]
            if kategori:
                filtered = [x for x in favorit_all if x[2] == kategori]
            else:
                filtered = favorit_all
            label = f"{kategori} " if kategori else ""
            lines = [f"Ini menu {label}favorit pelanggan kami:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Customer banget! Mau dicoba?")
            return "\n".join(lines)

        # --- FILTER: ngantuk → rekomendasi kafein & penyemangat ---
        if filter_type == "ngantuk":
            ngantuk_items = [
                ("Kopi Hitam", 15000, "minuman"),
                ("Cappuccino", 25000, "minuman"),
                ("Cafe Latte", 30000, "minuman"),
                ("Matcha Latte", 32000, "minuman"),
                ("Teh Tarik", 18000, "minuman"),
                ("Milkshake Coklat", 35000, "minuman"),
                ("Nasi Goreng Spesial", 35000, "makanan"),
                ("Mie Goreng Jawa", 28000, "makanan"),
            ]
            if kategori == "makanan":
                filtered = [x for x in ngantuk_items if x[2] == "makanan"]
            elif kategori == "minuman":
                filtered = [x for x in ngantuk_items if x[2] == "minuman"]
            else:
                filtered = ngantuk_items
            lines = ["Ngantuk? Ini dia penyemangat yang pas:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Dijamin melek lagi! Ada yang mau dipesan?")
            return "\n".join(lines)

        # --- FILTER: manis → rekomendasi minuman manis ---
        if filter_type == "manis":
            manis_items = [
                ("Jus Jeruk", 15000, "minuman"),
                ("Jus Mangga", 18000, "minuman"),
                ("Milkshake Coklat", 35000, "minuman"),
                ("Matcha Latte", 32000, "minuman"),
                ("Cappuccino", 25000, "minuman"),
                ("Teh Tarik", 18000, "minuman"),
                ("Soft Drink", 10000, "minuman"),
            ]
            if kategori == "makanan":
                filtered = [x for x in manis_items if x[2] == "makanan"]
            else:
                filtered = [x for x in manis_items if x[2] == "minuman"]
            lines = ["Yang manis-manis nih, cocok buat kamu:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Manisnya pas! Mau pesan salah satu?")
            return "\n".join(lines)

        # --- FILTER: pedas → rekomendasi makanan pedas ---
        if filter_type == "pedas":
            pedas_items = [
                ("Nasi Goreng Spesial", 35000, "makanan"),
                ("Mie Goreng Jawa", 28000, "makanan"),
                ("Ayam Goreng Krispi", 35000, "makanan"),
                ("Sate Ayam", 40000, "makanan"),
            ]
            if kategori == "minuman":
                filtered = []
            else:
                filtered = pedas_items
            lines = ["Yang pedas-pedas nih, siap-siap keringatan:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Pedasnya bikin nagih! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: anak → rekomendasi ramah anak ---
        if filter_type == "anak":
            anak_items = [
                ("Kentang Goreng", 20000, "makanan"),
                ("Salad Buah", 25000, "makanan"),
                ("Pizza Margherita", 55000, "makanan"),
                ("Jus Jeruk", 15000, "minuman"),
                ("Jus Mangga", 18000, "minuman"),
                ("Milkshake Coklat", 35000, "minuman"),
                ("Soft Drink", 10000, "minuman"),
                ("Air Mineral", 5000, "minuman"),
            ]
            if kategori == "makanan":
                filtered = [x for x in anak_items if x[2] == "makanan"]
            elif kategori == "minuman":
                filtered = [x for x in anak_items if x[2] == "minuman"]
            else:
                filtered = anak_items
            lines = ["Cocok buat si kecil! Menu ramah anak:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Anak-anak pasti suka! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: lapar → rekomendasi makanan berat ---
        if filter_type == "lapar":
            lapar_items = _sorted_items(kat=kategori or "makanan")
            filtered = [x for x in lapar_items if x[2] == "makanan"][:5]
            lines = ["Lapar? Ini menu yang bakal bikin kenyang:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Dijamin kenyang! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: no_kopi → rekomendasi tanpa kopi ---
        if filter_type == "no_kopi":
            kopi_items = ["kopi hitam", "cappuccino", "cafe latte"]
            semua = _sorted_items(kat=kategori)
            filtered = [x for x in semua if x[0].lower() not in kopi_items][:6]
            lines = ["Gak suka kopi? Tenang, ini alternatifnya:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Tetap bisa dinikmati! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: nongkrong → rekomendasi cocok nongkrong ---
        if filter_type == "nongkrong":
            nongkrong_items = [
                ("Kopi Hitam", 15000, "minuman"),
                ("Cappuccino", 25000, "minuman"),
                ("Teh Tarik", 18000, "minuman"),
                ("Kentang Goreng", 20000, "makanan"),
                ("Milkshake Coklat", 35000, "minuman"),
                ("Matcha Latte", 32000, "minuman"),
                ("Jus Jeruk", 15000, "minuman"),
                ("Sandwich Tuna", 30000, "makanan"),
            ]
            if kategori == "makanan":
                filtered = [x for x in nongkrong_items if x[2] == "makanan"]
            elif kategori == "minuman":
                filtered = [x for x in nongkrong_items if x[2] == "minuman"]
            else:
                filtered = nongkrong_items
            lines = ["Lagi nongkrong? Ini menu yang pas buat santai:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Santai sambil ngopi atau ngemil! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: wajib dicoba / pertama kali → best seller ---
        if filter_type == "wajib":
            wajib_items = [
                ("Nasi Goreng Spesial", 35000, "makanan"),
                ("Cappuccino", 25000, "minuman"),
                ("Chicken Steak", 50000, "makanan"),
                ("Matcha Latte", 32000, "minuman"),
                ("Sate Ayam", 40000, "makanan"),
                ("Milkshake Coklat", 35000, "minuman"),
            ]
            if kategori == "makanan":
                filtered = [x for x in wajib_items if x[2] == "makanan"]
            elif kategori == "minuman":
                filtered = [x for x in wajib_items if x[2] == "minuman"]
            else:
                filtered = wajib_items
            lines = ["Selamat datang! Ini menu yang wajib kamu coba:"]
            for nama, harga, kat in filtered:
                lines.append(f"  - {nama} : Rp{harga:,}")
            lines.append("")
            lines.append("Dijamin nagih! Mau pesan?")
            return "\n".join(lines)

        # --- FILTER: kategori (sebelum cuaca, agar "rekomendasi makanan yang panas" → tampil makanan, bukan minuman segar) ---
        if kategori:
            if len(kategori_list) >= 2:
                # Kombinasi kedua kategori
                items = _sorted_items()
                header = "Rekomendasi makanan dan minuman kami:"
            else:
                items = _sorted_items(kat=kategori)
                header = f"Rekomendasi {kategori} kami:"
            rekom_lines = [f"  - {nama} : Rp{harga:,}" for nama, harga, kat in items[:4]]
            lines = [header] + rekom_lines + ["", "Tertarik untuk memesan?"]
            return "\n".join(lines)

        # --- FILTER: cuaca dingin → rekomendasi hangat ---
        if filter_type == "dingin":
            return (
                "Wah lagi dingin-dingin nih! Cocoknya pesan yang anget-anget:\n\n"
                "  - Nasi Goreng Spesial : Rp35,000\n"
                "  - Mie Goreng Jawa : Rp28,000\n"
                "  - Cappuccino : Rp25,000\n"
                "  - Cafe Latte : Rp30,000\n"
                "  - Matcha Latte : Rp32,000\n"
                "  - Teh Tarik : Rp18,000\n"
                "  - Chicken Steak : Rp50,000\n\n"
                "Hangat-hangat, bikin badan adem! Mau pesan?"
            )

        # --- FILTER: cuaca panas → rekomendasi segar ---
        if filter_type == "hangat":
            return (
                "Cuaca lagi panas ya? Ini minuman segar yang cocok:\n\n"
                "  - Jus Jeruk : Rp15,000\n"
                "  - Jus Mangga : Rp18,000\n"
                "  - Milkshake Coklat : Rp35,000\n"
                "  - Soft Drink : Rp10,000\n"
                "  - Air Mineral : Rp5,000\n"
                "  - Salad Buah : Rp25,000\n\n"
                "Seger banget! Ada yang dipesan?"
            )

        # --- DEFAULT: rekomendasi umum ---
        rekom = self.menu.get_recommendations()
        return self.menu.intents["rekomendasi"]["response_template"].format(
            recommendations=rekom
        )

    def _respon_budget(self, aksi):
        """Rekomendasi item berdasarkan budget + kategori."""
        budget = aksi.get("budget")
        kategori = aksi.get("kategori")
        kategori_list = aksi.get("kategori_list", [])
        if not budget:
            teks = aksi.get("text_bersih", "")
            if teks and re.search(r"\b(paket)\b", teks.lower()):
                items = []
                for kat_name, kat_data in self.menu.kategori.items():
                    if kategori and kat_name != kategori:
                        continue
                    for nama, harga in kat_data["items"].items():
                        items.append((nama.title(), harga, kat_name))
                items.sort(key=lambda x: x[1])
                filtered = items[:5]
                label = f"untuk {kategori}" if kategori else ""
                header = f"Kami tidak memiliki paket khusus, tapi ini menu termurah yang bisa dipilih:" if not label else f"Tidak ada paket khusus, ini {label} termurah:"
                lines = [header]
                for nama, harga, kat in filtered:
                    lines.append(f"  - {nama} : Rp{harga:,}")
                lines.append("")
                lines.append("Ada yang menarik? Bisa langsung pesan!")
                return "\n".join(lines)
            if teks and re.search(r"\b(hemat|murah|irit)\b", teks.lower()):
                items = []
                for kat_name, kat_data in self.menu.kategori.items():
                    if kategori and kat_name != kategori:
                        continue
                    for nama, harga in kat_data["items"].items():
                        items.append((nama.title(), harga, kat_name))
                items.sort(key=lambda x: x[1])
                filtered = items[:5]
                label = f"untuk {kategori}" if kategori else "yang paling hemat"
                lines = [f"Ini menu {label} di Kopiku Cafe:"]
                for nama, harga, kat in filtered:
                    lines.append(f"  - {nama} : Rp{harga:,}")
                lines.append("")
                lines.append("Murah meriah! Ada yang mau dipesan?")
                return "\n".join(lines)
            return "Maaf, saya kurang paham budget-nya. Bisa sebutkan nominalnya? Contoh: budget Rp30.000"

        # Tentukan kategori target
        if len(kategori_list) >= 2:
            kat_target = kategori_list  # "kombinasi makanan dan minuman"
        elif kategori:
            kat_target = [kategori]
        else:
            kat_target = None

        # Kumpulkan semua item yang sesuai budget
        cocok = []
        for kat_name, kat_data in self.menu.kategori.items():
            for item_name, item_price in kat_data["items"].items():
                if item_price <= budget:
                    if kat_target is None or kat_name in kat_target:
                        cocok.append((item_name.title(), item_price, kat_name))

        if not cocok:
            return f"Maaf, tidak ada menu dengan harga Rp{budget:,} atau kurang."

        # Urutkan termurah
        cocok.sort(key=lambda x: x[1])

        # Header
        if len(kategori_list) >= 2:
            header = f"Dengan budget Rp{budget:,}, ini kombinasi makanan dan minuman yang bisa kamu dapatkan:"
        elif kategori:
            header = f"Dengan budget Rp{budget:,}, ini {kategori} yang bisa kamu dapatkan:"
        else:
            header = f"Dengan budget Rp{budget:,}, ini pilihan yang cocok buat kamu:"

        lines = [header, ""]
        for nama, price, kat in cocok:
            lines.append(f"  - {nama} : Rp{price:,}")
        lines.append("")
        lines.append("Ada yang menarik? Mau pesan salah satu?")

        return "\n".join(lines)

    def _respon_cek_tersedia(self, aksi):
        """Menjawab apakah item tersedia di menu."""
        item = aksi.get("item", "")
        harga = aksi.get("harga", 0)
        if item:
            return f"Ya, {item.title()} tersedia di Kopiku Cafe! Harganya Rp{harga:,}. Mau pesan? Ketik 'pesan {item.lower()}'"
        return self._respon_item_tidak_ditemukan(aksi)

    def _respon_harga(self, aksi):
        """Menampilkan harga item tertentu."""
        item = aksi.get("item", "").title()
        harga = aksi.get("harga", 0)
        return f"Harga {item} adalah Rp{harga:,}. Mau pesan? Ketik 'pesan {item.lower()}'"

    def _respon_bantuan(self, _):
        """Menampilkan panduan penggunaan."""
        return self.menu.intents["bantuan"]["response_template"]

    def _respon_terima_kasih(self, _):
        """Merespon ucapan terima kasih."""
        return random.choice([
            "Sama-sama! Ada lagi yang bisa dibantu?",
            "Terima kasih kembali! Apakah ada pesanan lain?",
            "Senang bisa membantu! Ada yang lain?",
        ])

    def _respon_selesai(self, _):
        """Mengakhiri sesi dialog."""
        return self.menu.intents["keluar"]["response_template"]

    def _respon_tanya_item(self, _):
        """Meminta user menyebutkan item yang ingin dipesan."""
        return "Maaf, saya belum menangkap nama menu yang Anda maksud. Bisa sebutkan nama makanannya? Contoh: nasi goreng, mie goreng, atau burger."

    def _respon_tanya_kuantitas(self, _):
        """Meminta user menyebutkan jumlah pesanan."""
        return "Untuk berapa porsi? Contoh: 2 porsi atau 1 saja."

    def _respon_minta_konfirmasi(self, aksi):
        """
        EXPLICIT CONFIRMATION STRATEGY:
        Mengulangi pesanan user dan meminta konfirmasi.
        Ini adalah bentuk explicit confirmation seperti yang diminta
        dalam spesifikasi tugas.
        """
        item = aksi.get("item")
        qty = aksi.get("kuantitas")
        ukuran = aksi.get("ukuran")

        if not item:
            return self._respon_tanya_item(aksi)

        item_nama = item.title()
        qty_str = str(qty) if qty else "?"

        if ukuran and ukuran != "None":
            return (
                f"Jadi, Anda memesan {qty_str} {item_nama} ukuran {ukuran}, "
                f"apakah benar? (Ya/Tidak)"
            )
        else:
            return (
                f"Jadi, Anda memesan {qty_str} {item_nama}, "
                f"apakah benar? (Ya/Tidak)"
            )

    def _respon_pesanan_berhasil(self, aksi):
        """Memberikan konfirmasi pesanan berhasil diproses."""
        item = aksi.get("item")
        qty = aksi.get("kuantitas")
        total = aksi.get("harga_total", 0)

        item_nama = item.title() if item else "pesanan Anda"
        qty_str = str(qty) if qty else "beberapa"

        return (
            f"Pesanan berhasil! {qty_str} {item_nama} sedang diproses.\n"
            f"Total: Rp{total:,}\n"
            "Terima kasih sudah memesan di Kopiku Cafe. Ada lagi yang bisa dibantu?"
        )

    def _respon_pesanan_dibatalkan(self, _):
        """Memberitahu bahwa pesanan dibatalkan."""
        return "Pesanan dibatalkan. Silakan pesan lagi jika ingin memesan sesuatu yang lain."

    def _respon_item_tidak_ditemukan(self, _):
        """Memberitahu bahwa item tidak ada di menu."""
        return (
            "Maaf, menu yang Anda sebutkan tidak tersedia. "
            "Ketik 'menu' untuk melihat daftar menu lengkap kami."
        )

    def _respon_tidak_dikenali(self, aksi):
        """
        ERROR HANDLING: Fallback untuk input yang tidak dikenali.
        Memberikan prompt perbaikan seperti yang diminta dalam spesifikasi.
        """
        message = aksi.get("message") if aksi else None
        if message:
            return message
        return random.choice([
            "Maaf, saya tidak memahami pesanan Anda. Bisa sebutkan kembali menu yang ingin dipesan?",
            "Mohon maaf, saya kurang mengerti. Coba ulangi dengan kata-kata yang berbeda?",
            "Maaf, saya tidak bisa memproses input tersebut. Silakan ketik 'bantuan' untuk panduan.",
        ])


# ============================================================================
# 6. CHATBOT (Orkestrator Utama)
# Menggabungkan seluruh pipeline: NLU -> Dialogue Manager (Frame) -> NLG
# ============================================================================
class ChatBot:
    """
    Kelas utama yang mengorkestrasi pipeline dialogue system:
        NLU -> FrameManager (Dialogue Manager) -> NLG

    Contoh penggunaan:
        bot = ChatBot()
        respon = bot.chat("Halo")
        print(respon)
        respon = bot.chat("Saya mau pesan nasi goreng")
        print(respon)
    """

    def __init__(self, menu_path="menu_data.json"):
        self.menu_loader = MenuLoader(menu_path)
        self.nlu = NLU(self.menu_loader)
        self.frame_manager = FrameManager(self.menu_loader)
        self.nlg = NLG(self.menu_loader)

    def chat(self, user_input):
        """
        Method utama untuk memproses input user dan menghasilkan respons.

        Pipeline:
        1. Terima input teks dari user
        2. NLU: Proses input (bersihkan, kenali intent, ekstrak entities)
        3. FrameManager: Update frame dan tentukan aksi dialog
        4. NLG: Generate respons teks berdasarkan aksi

        Args:
            user_input: string teks dari user

        Returns:
            string teks respons chatbot
        """
        if not user_input or not user_input.strip():
            return "Silakan ketik pesan Anda."

        # Step 1 & 2: NLU
        nlu_result = self.nlu.proses(user_input)

        # Step 3: Frame Manager
        aksi_dialog = self.frame_manager.update_frame(nlu_result)

        # Step 4: NLG
        respons = self.nlg.generate(aksi_dialog)

        return respons

    def is_selesai(self):
        """Mengecek apakah user sudah meminta keluar."""
        return self.frame_manager.state == FrameManager.FRAME_STATE_EXIT


# ============================================================================
# MAIN (untuk testing via command line)
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Selamat datang di Kopiku Cafe - Chatbot")
    print("  Ketik 'menu' untuk lihat daftar | 'selesai' untuk keluar")
    print("=" * 60)

    bot = ChatBot()

    while not bot.is_selesai():
        user_input = input("\nAnda: ")
        respons = bot.chat(user_input)
        print(f"Bot: {respons}")
