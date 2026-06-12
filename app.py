
import streamlit as st
from chatbot_core import ChatBot


# ============================================================================
# 1. INJECTION CSS KUSTOM
# ============================================================================
def inject_custom_css():
    """Menyuntikkan gaya kustom: Google Fonts, warna latar, balon chat, tombol, dll."""
    st.markdown("""
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,400&display=swap" rel="stylesheet">
        <style>
            html, body, [class*="css"]  {
                font-family: 'Plus Jakarta Sans', sans-serif;
            }

            .stApp {
                background-color: #FAF8F5;
            }

            /* ---------- HEADER BANNER ---------- */
            .header-banner {
                background: linear-gradient(135deg, #4A2C2A 0%, #6F4E37 40%, #8B6914 100%);
                padding: 22px 32px;
                border-radius: 18px;
                margin: 16px 0 20px 0;
                box-shadow: 0 8px 28px rgba(74, 44, 42, 0.22);
                display: flex;
                align-items: center;
                gap: 18px;
                position: relative;
                overflow: hidden;
            }
            .header-banner::before {
                content: "";
                position: absolute;
                top: -40%;
                right: -10%;
                width: 220px;
                height: 220px;
                background: rgba(255,255,255,0.04);
                border-radius: 50%;
            }
            .header-banner::after {
                content: "";
                position: absolute;
                bottom: -30%;
                left: -5%;
                width: 160px;
                height: 160px;
                background: rgba(255,255,255,0.03);
                border-radius: 50%;
            }
            .header-icon {
                font-size: 2.3rem;
                line-height: 1;
                flex-shrink: 0;
                position: relative;
                z-index: 1;
            }
            .header-text {
                position: relative;
                z-index: 1;
            }
            .header-title {
                color: #FFFFFF;
                font-size: 1.65rem;
                font-weight: 700;
                margin: 0;
                letter-spacing: -0.3px;
                line-height: 1.2;
            }
            .header-sub {
                color: rgba(255,255,255,0.78);
                font-size: 0.88rem;
                font-weight: 400;
                margin: 2px 0 0 0;
            }

            /* ---------- CHAT BALON ala ChatGPT ---------- */
            /* Container utama chat — beri ruang lega */
            .stChatMessage {
                padding: 0 !important;
                margin-bottom: 4px !important;
            }
            /* Setiap blok pesan */
            [data-testid="stChatMessage"] {
                padding: 12px 20px !important;
                border-radius: 0 !important;
                max-width: 100% !important;
                border: none !important;
                display: flex !important;
                align-items: flex-start !important;
                gap: 12px !important;
            }
            /* Hapus semua efek hover pada pesan */
            [data-testid="stChatMessage"]:hover {
                transform: none !important;
                box-shadow: none !important;
            }
            /* Konten teks di dalam pesan */
            [data-testid="stChatMessageContent"] {
                padding: 0 !important;
                line-height: 1.65 !important;
            }
            [data-testid="stChatMessageContent"] p {
                margin: 0 !important;
            }

            /* ---- USER MESSAGE ---- */
            /* Bubble krem di kanan, rata kanan */
            [data-testid="stChatMessage"][data-stchatmessage-user="true"] {
                background: transparent !important;
                color: #2D2D2D !important;
                flex-direction: row-reverse !important;
                text-align: right !important;
            }
            [data-testid="stChatMessage"][data-stchatmessage-user="true"] p,
            [data-testid="stChatMessage"][data-stchatmessage-user="true"] li {
                color: #2D2D2D !important;
            }
            [data-testid="stChatMessage"][data-stchatmessage-user="true"] [data-testid="stChatMessageContent"] {
                background: #EDE5DC !important;
                padding: 10px 18px !important;
                border-radius: 18px 18px 4px 18px !important;
                display: inline-block !important;
                max-width: 72% !important;
                text-align: left !important;
            }

            /* ---- ASSISTANT MESSAGE ---- */
            /* Tanpa latar, rata kiri */
            [data-testid="stChatMessage"]:not([data-stchatmessage-user="true"]) {
                background: transparent !important;
                color: #2D2D2D !important;
            }
            [data-testid="stChatMessage"]:not([data-stchatmessage-user="true"]) p,
            [data-testid="stChatMessage"]:not([data-stchatmessage-user="true"]) li {
                color: #2D2D2D !important;
            }
            [data-testid="stChatMessage"]:not([data-stchatmessage-user="true"]) [data-testid="stChatMessageContent"] {
                max-width: 80% !important;
            }

            /* ---- AVATAR ---- */
            [data-testid="stChatMessageAvatar"] {
                font-size: 1.2rem !important;
                min-width: 32px !important;
                height: 32px !important;
                display: flex !important;
                align-items: center !important;
                justify-content: center !important;
                flex-shrink: 0 !important;
            }

            /* ---------- SIDEBAR ---------- */
            section[data-testid="stSidebar"] {
                background-color: #FFFFFF;
                border-right: 1px solid #EDE8E3;
            }
            section[data-testid="stSidebar"] .stMarkdown h3 {
                font-weight: 700;
                color: #4A2C2A;
                font-size: 1.15rem;
            }
            .menu-card {
                background: #FFFFFF;
                border-left: 4px solid #6F4E37;
                border-radius: 10px;
                padding: 10px 14px;
                margin-bottom: 8px;
                box-shadow: 0 1px 4px rgba(0,0,0,0.04);
                transition: all 0.2s;
            }
            .menu-card:hover {
                box-shadow: 0 3px 12px rgba(111,78,55,0.10);
            }
            .menu-card .item-name {
                font-weight: 600;
                font-size: 0.9rem;
                color: #2D2D2D;
            }
            .menu-card .item-price {
                font-size: 0.82rem;
                color: #8B6914;
                font-weight: 500;
            }
            .menu-section-title {
                font-weight: 700;
                font-size: 0.95rem;
                color: #4A2C2A;
                margin: 18px 0 10px 0;
                padding-bottom: 4px;
                border-bottom: 2px solid #EDE8E3;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            /* ---------- RESET BUTTON ---------- */
            div.stButton > button {
                background: #6F4E37 !important;
                color: #FFFFFF !important;
                font-weight: 700 !important;
                font-size: 0.88rem !important;
                border: none !important;
                border-radius: 10px !important;
                padding: 8px 20px !important;
                width: 100%;
                transition: all 0.2s ease !important;
                box-shadow: 0 2px 8px rgba(111,78,55,0.15) !important;
                cursor: pointer !important;
            }
            div.stButton > button:hover {
                background: #5A3D35 !important;
                box-shadow: 0 4px 16px rgba(111,78,55,0.25) !important;
                transform: translateY(-1px);
            }
            div.stButton > button:active {
                transform: translateY(1px) !important;
                box-shadow: 0 1px 4px rgba(111,78,55,0.15) !important;
            }

            /* ---------- CHAT INPUT ---------- */
            .stChatInputContainer {
                padding-top: 8px !important;
            }
            .stChatInputContainer > div {
                border: 2px solid #EDE8E3 !important;
                border-radius: 16px !important;
                background: #FFFFFF !important;
                box-shadow: 0 2px 12px rgba(0,0,0,0.05) !important;
                transition: all 0.2s ease !important;
            }
            .stChatInputContainer > div:focus-within {
                border-color: #8B6914 !important;
                box-shadow: 0 4px 20px rgba(139,105,20,0.12) !important;
            }
            .stChatInputContainer textarea {
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                font-size: 0.9rem !important;
            }

            /* ---------- SCROLLBAR ---------- */
            ::-webkit-scrollbar {
                width: 6px;
            }
            ::-webkit-scrollbar-track {
                background: #FAF8F5;
            }
            ::-webkit-scrollbar-thumb {
                background: #D4C5B2;
                border-radius: 8px;
            }
            ::-webkit-scrollbar-thumb:hover {
                background: #B8A690;
            }

            /* ---------- FOOTER ---------- */
            .footer-credit {
                text-align: center;
                color: #B8A690;
                font-size: 0.72rem;
                padding: 12px 0 4px 0;
                border-top: 1px solid #EDE8E3;
                margin-top: 10px;
            }

            /* Hilangkan default Streamlit divider / garis */
            hr {
                margin: 6px 0 !important;
            }
        </style>
    """, unsafe_allow_html=True)


# ============================================================================
# 2. INISIALISASI SESSION STATE
# ============================================================================
def init_session():
    """Inisialisasi state chatbot dan riwayat chat di session Streamlit."""
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = ChatBot()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "first_greeting" not in st.session_state:
        st.session_state.first_greeting = True


# ============================================================================
# 3. HEADER PREMIUM
# ============================================================================
def render_header():
    """Render header banner premium dengan gradient kopi."""
    st.markdown("""
        <div class="header-banner">
            <div class="header-icon">☕</div>
            <div class="header-text">
                <div class="header-title">Kopiku Cafe</div>
                <div class="header-sub">Asisten pesanan online — siap membantu Anda</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ============================================================================
# 4. RIWAYAT CHAT
# ============================================================================
def render_chat_history():
    """Menampilkan seluruh riwayat chat dengan avatar kustom."""
    for msg in st.session_state.messages:
        avatar = "☕" if msg["role"] == "assistant" else "👤"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])


# ============================================================================
# 5. INPUT & PEMROSESAN PESAN
# ============================================================================
def handle_user_input():
    """Memproses input user dan menghasilkan respons bot."""

    # Greeting otomatis saat pertama kali
    if st.session_state.first_greeting:
        greeting = (
            "Halo! Selamat datang di Kopiku Cafe. Saya adalah asisten virtual yang siap membantu Anda.\n\n"
            "**Yang bisa saya lakukan:**\n"
            "- Melihat menu (ketik: *menu*)\n"
            "- Rekomendasi menu (ketik: *rekomendasi*)\n"
            "- Cek harga (ketik: *harga [nama menu]*)\n"
            "- Memesan makanan/minuman (ketik: *pesan [nama menu]*)\n"
            "- Bantuan (ketik: *bantuan*)\n\n"
            "Silakan mulai dengan bertanya atau memesan!"
        )
        st.session_state.messages.append({"role": "assistant", "content": greeting})
        st.session_state.first_greeting = False
        st.rerun()

    prompt = st.chat_input("Ketik pesan Anda di sini...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        bot = st.session_state.chatbot
        response = bot.chat(prompt)

        st.session_state.messages.append({"role": "assistant", "content": response})

        if bot.is_selesai():
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "Chatbot dihentikan. Refresh halaman untuk memulai sesi baru.",
                }
            )

        st.rerun()


# ============================================================================
# 6. SIDEBAR KARTU MENU
# ============================================================================
def _render_menu_card(name, price):
    """Render satu kartu menu."""
    st.markdown(f"""
        <div class="menu-card">
            <div class="item-name">{name}</div>
            <div class="item-price">Rp{price:,}</div>
        </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render sidebar dengan kartu menu modern dan tombol reset."""
    menu_makanan = [
        ("Nasi Goreng Spesial", 35000),
        ("Mie Goreng Jawa", 28000),
        ("Burger Daging Sapi", 45000),
        ("Pizza Margherita", 55000),
        ("Chicken Steak", 50000),
        ("Kentang Goreng", 20000),
        ("Salad Buah", 25000),
        ("Sandwich Tuna", 30000),
        ("Ayam Goreng Krispi", 35000),
        ("Sate Ayam", 40000),
    ]
    menu_minuman = [
        ("Kopi Hitam", 15000),
        ("Cappuccino", 25000),
        ("Cafe Latte", 30000),
        ("Matcha Latte", 32000),
        ("Teh Tarik", 18000),
        ("Jus Jeruk", 15000),
        ("Jus Mangga", 18000),
        ("Air Mineral", 5000),
        ("Soft Drink", 10000),
        ("Milkshake Coklat", 35000),
    ]

    with st.sidebar:
        # Logo & judul sidebar
        st.markdown("""
            <div style="display:flex;align-items:center;gap:10px;margin:0 0 4px 0;">
                <span style="font-size:1.6rem;">☕</span>
                <span style="font-weight:700;font-size:1.15rem;color:#4A2C2A;">Kopiku Cafe</span>
            </div>
            <p style="color:#B8A690;font-size:0.8rem;margin:0 0 12px 0;">Menu & Pengaturan</p>
        """, unsafe_allow_html=True)

        # Menu Makanan
        st.markdown('<div class="menu-section-title">🍽️ Makanan</div>', unsafe_allow_html=True)
        for nama, harga in menu_makanan:
            _render_menu_card(nama, harga)

        # Menu Minuman
        st.markdown('<div class="menu-section-title">🥤 Minuman</div>', unsafe_allow_html=True)
        for nama, harga in menu_minuman:
            _render_menu_card(nama, harga)

        # Spacer & tombol reset
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Reset Percakapan", use_container_width=True):
            st.session_state.chatbot = ChatBot()
            st.session_state.messages = []
            st.session_state.first_greeting = True
            st.rerun()

        # Footer sidebar
        st.markdown('<div class="footer-credit">Tugas Akhir PNL — T19203</div>', unsafe_allow_html=True)


# ============================================================================
# 7. MAIN
# ============================================================================
def main():
    """Fungsi utama aplikasi."""
    st.set_page_config(
        page_title="Kopiku Cafe — Chatbot",
        page_icon="☕",
        layout="centered",
    )

    inject_custom_css()
    init_session()

    render_header()
    render_sidebar()
    render_chat_history()
    handle_user_input()


if __name__ == "__main__":
    main()
