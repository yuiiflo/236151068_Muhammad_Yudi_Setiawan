import os
import threading
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.cluster import KMeans


from normalizer_module import (
    import_files_to_database, clean_database, aggregate_database, build_eda_statistics,
    normalize_database, fetch_table, available_months, db_path, reset_database
)
from kmeans_module import run_kmeans_auto, run_kmeans_manual, _prepare_numeric
from plot_trends import plot_cluster_scatter, plot_silhouette_cluster_bars

APP_BG = "#eef4f7"
SIDEBAR = "#0f766e"
SIDEBAR2 = "#115e59"
SIDEBAR_TEXT = "#f8fafc"
SIDEBAR_MUTED = "#cbd5e1"
TEXT = "#1f2937"
MUTED = "#6b7280"
BLUE = "#2563eb"
GREEN = "#059669"
PURPLE = "#7c3aed"
ORANGE = "#ea580c"
RED = "#dc2626"
BORDER = "#c8d7dd"
CARD_BG = "#ffffff"
HEADER_BG = "#e6fffb"
SOFT_BLUE = "#e0f2fe"

STEPS = [
    (0, "Business Understanding", "konteks masalah, tujuan, dan kebutuhan bisnis"),
    (1, "Data Acquisition", "memilih file absensi dan import sheet Absent"),
    (2, "Data Cleaning", "validasi data karyawan dan pembersihan data"),
    (3, "Encoding, Agregasi & Fitur", "encoding, agregasi, dan pembentukan atribut klasterisasi"),
    (4, "EDA Data & Fitur", "EDA ringkas: encoding, tren bulanan, dan fitur K-Means"),
    (5, "Normalisasi", "penyamaan skala fitur"),
    (6, "Elbow & Silhouette", "menentukan kandidat K sebelum clustering final"),
    (7, "Clustering Final & Evaluasi", "pilih K final, bentuk cluster, lalu evaluasi"),
    (8, "Analisis dan Interpretasi Klaster", "menganalisis karakteristik cluster dengan data asli dan denormalisasi"),
]
STEP_MAP = {num: (title, sub) for num, title, sub in STEPS}

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Data Mining K-Means | Analisis Pola Presensi Karyawan")
        self.geometry("1440x900")
        self.minsize(1120, 700)
        self.configure(bg=APP_BG)
        self.base_dir = os.getcwd()
        self.active_step = 0
        self.done_steps = {0}
        self.selected_files = self._auto_find_excel_files()
        # Setiap file otomatis terdeteksi, tetapi user tetap bisa memilih bulan/file mana yang dipakai.
        self.file_vars = {str(f): tk.BooleanVar(value=True) for f in self.selected_files}
        self.df_norm = fetch_table("normalized_all", self.base_dir)
        self.df_cluster = fetch_table("hasil_klaster", self.base_dir)
        self.import_busy = False
        self._fig_refs = []
        self._apply_table_style()
        self._build_ui()
        self.refresh_status()
        # Saat aplikasi dibuka, langsung tampilkan daftar file absensi yang terdeteksi.
        # Pipeline tidak dijalankan otomatis agar dosen/user bisa memilih beberapa bulan saja.
        self.show_step(1 if self.selected_files else 0)

    def _auto_find_excel_files(self):
        files = []
        candidates = []
        for pattern in ("*.xlsx", "data/*.xlsx", "data/**/*.xlsx", "Absensi/*.xlsx", "Absensi/**/*.xlsx"):
            candidates.extend(Path(self.base_dir).glob(pattern))
        seen = set()
        for p in sorted(candidates):
            name_low = p.name.lower()
            if p in seen or p.name.startswith("~$"):
                continue
            if any(skip in name_low for skip in ["hasil", "cluster", "normalisasi", "cleaned"]):
                continue
            seen.add(p)
            files.append(str(p))
        return files


    def set_status_message(self, message):
        try:
            self.status_msg.config(text=message)
        except Exception:
            pass

    def _apply_table_style(self):
        """Merapikan tabel agar teks tidak mudah terpotong."""
        try:
            style = ttk.Style(self)
            style.configure("Treeview", font=("Trebuchet MS", 9), rowheight=28, borderwidth=0)
            style.configure("Treeview.Heading", font=("Trebuchet MS", 9, "bold"), padding=(6, 6))
        except Exception:
            pass

    def _fit_column_widths(self, tree, data, cols, max_width=320, min_width=95):
        try:
            for idx, c in enumerate(cols):
                values = []
                if hasattr(data, "columns") and c in data.columns:
                    values = [str(v) for v in data[c].head(25).tolist()]
                elif isinstance(data, (list, tuple)):
                    for r in data:
                        try:
                            values.append(str(r[idx]))
                        except Exception:
                            values.append("")
                longest = max([len(str(c))] + [len(v) for v in values])
                width = max(min_width, min(max_width, longest * 8 + 28))
                tree.column(c, width=width, minwidth=min_width, anchor="w", stretch=False)
        except Exception:
            for c in cols:
                tree.column(c, width=140, anchor="w", stretch=False)

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.sidebar = tk.Frame(self, bg=SIDEBAR, width=330)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(4, weight=1)
        self.main = tk.Frame(self, bg=APP_BG)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)
        self._build_sidebar()
        self._build_main_shell()

    def _bind_mousewheel_to_canvas(self, canvas):
        # Mouse wheel aktif hanya saat pointer berada di area canvas tersebut.
        # Jadi sidebar kiri dan panel kanan bisa discroll masing-masing.
        def _on_mousewheel(event):
            if event.num == 4:
                canvas.yview_scroll(-3, "units")
            elif event.num == 5:
                canvas.yview_scroll(3, "units")
            else:
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind(_event):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", _on_mousewheel)
            canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind(_event):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        canvas.bind("<Enter>", _bind)
        canvas.bind("<Leave>", _unbind)

    def _build_sidebar(self):
        tk.Label(self.sidebar, text="ANALITIK PRESENSI", bg=SIDEBAR, fg="#ccfbf1", font=("Trebuchet MS", 9, "bold")).grid(row=0, column=0, sticky="w", padx=18, pady=(18, 0))
        tk.Label(self.sidebar, text="Dashboard Karyawan", bg=SIDEBAR, fg=SIDEBAR_TEXT, font=("Trebuchet MS", 18, "bold")).grid(row=1, column=0, sticky="w", padx=18, pady=(2, 0))
        tk.Label(self.sidebar, text="Ringkasan proses data mining presensi dari file Excel sampai evaluasi cluster.", bg=SIDEBAR, fg=SIDEBAR_MUTED, font=("Trebuchet MS", 9), wraplength=255, justify="left").grid(row=2, column=0, sticky="w", padx=18, pady=(4, 14))
        data_box = tk.Frame(self.sidebar, bg=SIDEBAR2)
        data_box.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 12))
        data_box.grid_columnconfigure(0, weight=1)
        tk.Label(data_box, text="SUMBER DATA", bg=SIDEBAR2, fg="#93c5fd", font=("Trebuchet MS", 8, "bold")).grid(row=0, column=0, sticky="w", padx=10, pady=(8, 0))
        self.lbl_db = tk.Label(data_box, text="", bg=SIDEBAR2, fg=SIDEBAR_TEXT, font=("Trebuchet MS", 9), justify="left", wraplength=285)
        self.lbl_db.grid(row=1, column=0, sticky="w", padx=10, pady=4)
        btn_row = tk.Frame(data_box, bg=SIDEBAR2)
        btn_row.grid(row=2, column=0, sticky="ew", padx=10, pady=(2, 10))
        self.btn_pick = self._button(btn_row, "Pilih File", self.pick_files, BLUE)
        self.btn_pick.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.btn_reset = self._button(btn_row, "Reset", self.reset_db, RED)
        self.btn_reset.pack(side="left", fill="x", expand=True)

        nav_wrap = tk.Frame(self.sidebar, bg=SIDEBAR)
        nav_wrap.grid(row=4, column=0, sticky="nsew")
        nav_wrap.grid_columnconfigure(0, weight=1)
        nav_wrap.grid_rowconfigure(1, weight=1)
        tk.Label(nav_wrap, text="ALUR KERJA", bg=SIDEBAR, fg="#ccfbf1", font=("Trebuchet MS", 8, "bold")).grid(row=0, column=0, sticky="w", padx=18, pady=(4, 6))

        # Sidebar kiri scrollable.
        self.nav_canvas = tk.Canvas(nav_wrap, bg=SIDEBAR, highlightthickness=0)
        self.nav_canvas.grid(row=1, column=0, sticky="nsew")
        nav_scroll = ttk.Scrollbar(nav_wrap, orient="vertical", command=self.nav_canvas.yview)
        nav_scroll.grid(row=1, column=1, sticky="ns")
        self.nav_canvas.configure(yscrollcommand=nav_scroll.set)
        self.nav = tk.Frame(self.nav_canvas, bg=SIDEBAR)
        self.nav_window = self.nav_canvas.create_window((0, 0), window=self.nav, anchor="nw")
        self.nav.bind("<Configure>", lambda e: self.nav_canvas.configure(scrollregion=self.nav_canvas.bbox("all")))
        self.nav_canvas.bind("<Configure>", lambda e: self.nav_canvas.itemconfigure(self.nav_window, width=e.width))
        self._bind_mousewheel_to_canvas(self.nav_canvas)

        # Area bawah sidebar dibiarkan kosong; proses dijalankan melalui menu tahap di sidebar.

    def _build_main_shell(self):
        top = tk.Frame(self.main, bg=HEADER_BG, height=82)
        top.grid(row=0, column=0, sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        self.title_lbl = tk.Label(top, text="", bg=HEADER_BG, fg=TEXT, font=("Trebuchet MS", 18, "bold"))
        self.title_lbl.grid(row=0, column=0, sticky="w", padx=18, pady=(12, 0))
        self.sub_lbl = tk.Label(top, text="", bg=HEADER_BG, fg=MUTED, font=("Trebuchet MS", 10))
        self.sub_lbl.grid(row=1, column=0, sticky="w", padx=18)
        self.action_bar = tk.Frame(top, bg=HEADER_BG)
        self.action_bar.grid(row=0, column=1, rowspan=2, sticky="e", padx=16)
        self.status_msg = tk.Label(top, text="", bg=HEADER_BG, fg=GREEN, font=("Trebuchet MS", 9, "italic"))
        self.status_msg.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 6))

        # Panel pengerjaan kanan scrollable vertikal saja.
        # Scroll horizontal global sengaja dihilangkan agar halaman tidak terasa "melebar".
        # Tabel yang kolomnya banyak tetap punya scrollbar horizontal masing-masing.
        self.content_canvas = tk.Canvas(self.main, bg=APP_BG, highlightthickness=0)
        self.content_canvas.grid(row=1, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(self.main, orient="vertical", command=self.content_canvas.yview)
        yscroll.grid(row=1, column=1, sticky="ns")
        self.content_canvas.configure(yscrollcommand=yscroll.set)
        self.content = tk.Frame(self.content_canvas, bg=APP_BG)
        self.content_id = self.content_canvas.create_window((0, 0), window=self.content, anchor="nw")
        self.content.bind("<Configure>", lambda e: self.content_canvas.configure(scrollregion=self.content_canvas.bbox("all")))
        self.content_canvas.bind("<Configure>", lambda e: self.content_canvas.itemconfigure(self.content_id, width=e.width))
        self._bind_mousewheel_to_canvas(self.content_canvas)

    def _button(self, parent, text, command, color):
        return tk.Button(parent, text=text, command=command, bg=color, fg="white", activebackground=color, activeforeground="white", relief="flat", cursor="hand2", padx=14, pady=9, bd=0, font=("Trebuchet MS", 9, "bold"))

    def _card(self, parent, title=None):
        card = tk.Frame(parent, bg=CARD_BG, bd=0, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="both", expand=True, padx=16, pady=10)
        if title:
            tk.Label(card, text=title, bg=CARD_BG, fg=TEXT, font=("Trebuchet MS", 13, "bold")).pack(anchor="w", padx=16, pady=(14, 6))
        return card

    def _clear_content(self):
        for w in self.content.winfo_children():
            w.destroy()
        for w in self.action_bar.winfo_children():
            w.destroy()
        self._fig_refs.clear()

    def refresh_status(self):
        months = available_months(self.base_dir)
        db_exists = os.path.exists(db_path(self.base_dir))
        txt = f"DB: {'tersedia' if db_exists else 'belum ada'}\nFile terdeteksi: {len(self.selected_files)}\nDipilih: {len(self.selected_file_paths())}\nBulan DB: {len(months)}"
        if months:
            txt += "\n" + ", ".join(m.capitalize() for m in months)
        self.lbl_db.config(text=txt)
        self.done_steps = {0}
        if months: self.done_steps.add(1)
        for idx, table in [(2,"cleaned_daily_all"),(3,"agregat_all"),(4,"eda_statistik"),(5,"normalized_all"),(6,"evaluasi_kmeans"),(7,"hasil_klaster")]:
            if not fetch_table(table, self.base_dir).empty:
                self.done_steps.add(idx)
        if not fetch_table("hasil_klaster", self.base_dir).empty and not fetch_table("agregat_all", self.base_dir).empty:
            self.done_steps.add(8)
        self._build_nav()

    def _build_nav(self):
        for w in self.nav.winfo_children():
            w.destroy()
        self.nav.grid_columnconfigure(0, weight=1)
        for i, (num, title, sub) in enumerate(STEPS, start=1):
            active = num == self.active_step
            done = num in self.done_steps
            bg = SIDEBAR if not active else SIDEBAR2
            fg = SIDEBAR_TEXT
            row = tk.Frame(self.nav, bg=bg, cursor="hand2")
            row.grid(row=i, column=0, sticky="ew", padx=12, pady=3)
            row.grid_columnconfigure(1, weight=1)
            for child in (row,):
                child.bind("<Button-1>", lambda e, n=num: self.show_step(n))

            status = "Selesai" if done else "Belum"
            status_fg = "#bbf7d0" if done else "#fef3c7"
            if active:
                status = "Dibuka"
                status_fg = "#bfdbfe"

            num_lbl = tk.Label(row, text=f"{i:02d}", bg=bg, fg="#ccfbf1", width=4,
                               font=("Trebuchet MS", 10, "bold"))
            num_lbl.grid(row=0, column=0, rowspan=2, sticky="n", padx=(4, 8), pady=6)
            num_lbl.bind("<Button-1>", lambda e, n=num: self.show_step(n))

            title_lbl = tk.Label(row, text=title, bg=bg, fg=fg,
                                 font=("Trebuchet MS", 9, "bold"), wraplength=210,
                                 justify="left", anchor="w")
            title_lbl.grid(row=0, column=1, sticky="ew", pady=(5, 0))
            title_lbl.bind("<Button-1>", lambda e, n=num: self.show_step(n))

            status_lbl = tk.Label(row, text=f"{status} - {sub}", bg=bg, fg=status_fg,
                                  font=("Trebuchet MS", 8), wraplength=210,
                                  justify="left", anchor="w")
            status_lbl.grid(row=1, column=1, sticky="ew", pady=(0, 6))
            status_lbl.bind("<Button-1>", lambda e, n=num: self.show_step(n))

            if active:
                tk.Frame(row, bg="#99f6e4", width=4).grid(row=0, column=2, rowspan=2, sticky="ns", padx=(6, 0))

    def show_step(self, num):
        self.active_step = num
        self.refresh_status()
        self._clear_content()
        title, sub = STEP_MAP.get(num, ("Tahap", ""))
        display_no = next((i + 1 for i, (sid, _, _) in enumerate(STEPS) if sid == num), num)
        self.title_lbl.config(text=f"Tahap {display_no}: {title}")
        self.sub_lbl.config(text=sub)
        render = getattr(self, f"render_step_{num}")
        render()
        # Setiap pindah tahap, posisi scroll dikembalikan ke atas supaya tidak muncul halaman kosong.
        self.after(30, lambda: self.content_canvas.yview_moveto(0))

    def log_box(self, parent):
        wrap = tk.Frame(parent, bg="#f8fafc", highlightthickness=1, highlightbackground="#cbd5e1")
        wrap.pack(fill="both", expand=True, padx=14, pady=(8, 14))
        tk.Label(wrap, text="Riwayat proses", bg="#f8fafc", fg=TEXT, font=("Trebuchet MS", 10, "bold")).pack(anchor="w", padx=12, pady=(8, 2))
        tk.Label(wrap, text="Bagian ini menampilkan file yang diproses, jumlah data yang berhasil masuk, dan catatan jika ada masalah.", bg="#f8fafc", fg=MUTED, font=("Trebuchet MS", 9), wraplength=760, justify="left").pack(anchor="w", padx=12, pady=(0, 6))
        text = tk.Text(wrap, height=8, bg="#ffffff", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Trebuchet MS", 9), padx=10, pady=8, wrap="word")
        text.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        text.tag_configure("ok", foreground="#047857")
        text.tag_configure("err", foreground="#b91c1c")
        text.tag_configure("info", foreground="#334155")
        text.tag_configure("title", foreground="#1d4ed8", font=("Trebuchet MS", 9, "bold"))
        return text


    def write_log(self, widget, msg):
        try:
            if widget is None or not widget.winfo_exists():
                return
            msg = str(msg)
            low = msg.lower()
            if "error" in low or "gagal" in low:
                prefix, tag = "[PERLU CEK] ", "err"
            elif "ok" in low or "berhasil" in low or "siap" in low or "selesai" in low:
                prefix, tag = "[BERHASIL] ", "ok"
            elif "mulai" in low or "database" in low or "file" in low:
                prefix, tag = "[INFO] ", "title"
            else:
                prefix, tag = "- ", "info"
            widget.insert("end", prefix + msg + "\n", tag)
            widget.see("end")
            self.update_idletasks()
        except tk.TclError:
            return


    def pick_files(self):
        files = filedialog.askopenfilenames(title="Pilih file Absensi Excel", filetypes=[("Excel", "*.xlsx")])
        if files:
            self.selected_files = list(files)
            self.file_vars = {str(f): tk.BooleanVar(value=True) for f in self.selected_files}
            self.refresh_status()
            self.show_step(1)

    def reset_db(self):
        if messagebox.askyesno("Reset database", "Hapus database hasil proses dan mulai ulang?"):
            reset_database(self.base_dir)
            self.df_norm = pd.DataFrame(); self.df_cluster = pd.DataFrame()
            self.refresh_status(); self.show_step(1)

    def run_thread(self, target, after=None):
        def worker():
            try:
                result = target()
                if after: self.after(0, lambda: after(result, None))
            except Exception as e:
                if after: self.after(0, lambda err=e: after(None, err))
        threading.Thread(target=worker, daemon=True).start()

    def render_step_0(self):
        page = tk.Frame(self.content, bg=APP_BG)
        page.pack(fill="both", expand=True, padx=22, pady=18)

        tk.Label(page, text="Business Understanding", bg=APP_BG, fg=TEXT,
                 font=("Trebuchet MS", 20, "bold")).pack(anchor="w")
        tk.Label(page,
                 text="Penerapan Data Mining Menggunakan Algoritma K-Means Clustering untuk Analisis Pola Presensi Karyawan pada PT Lestari Berkat Sejahtera",
                 bg=APP_BG, fg=TEXT, font=("Trebuchet MS", 11, "bold"), wraplength=920,
                 justify="left").pack(anchor="w", pady=(4, 18))

        sections = [
            ("1", "Kondisi saat ini",
             "Perusahaan sudah memiliki data presensi dari fingerprint yang ditarik setiap hari dan diolah menjadi laporan harian atau bulanan."),
            ("2", "Masalah bisnis",
             "Data presensi masih dipakai terutama sebagai laporan administratif, sehingga belum mengarah kepada analisis pola presensi karyawan secara terstruktur."),
            ("3", "Kebutuhan mitra",
             "Mitra membutuhkan program yang dapat membantu memberikan analisis pola presensi agar data presensi tidak hanya berhenti sebagai laporan, tetapi dapat menunjukkan kelompok pola presensi karyawan."),
            ("4", "Tujuan program",
             "Program menyediakan fitur yang diperlukan untuk penerapan K-Means Clustering, mulai dari import data, cleaning, encoding, agregasi, EDA, normalisasi, penentuan K dengan Elbow dan Silhouette, clustering final, sampai evaluasi hasil."),
            ("5", "Output yang diharapkan",
             "Output akhirnya adalah kelompok pola presensi karyawan berdasarkan kemiripan karakteristik presensi, disertai tabel hasil, visualisasi, dan metrik evaluasi cluster."),
        ]
        for no, title, body in sections:
            row = tk.Frame(page, bg=APP_BG)
            row.pack(fill="x", pady=7)
            tk.Label(row, text=no, bg="#0f766e", fg="white", width=3,
                     font=("Trebuchet MS", 10, "bold")).pack(side="left", anchor="n", padx=(0, 10))
            txt = tk.Frame(row, bg=APP_BG)
            txt.pack(side="left", fill="x", expand=True)
            tk.Label(txt, text=title, bg=APP_BG, fg=TEXT,
                     font=("Trebuchet MS", 11, "bold")).pack(anchor="w")
            tk.Label(txt, text=body, bg=APP_BG, fg=MUTED,
                     font=("Trebuchet MS", 10), wraplength=860,
                     justify="left").pack(anchor="w")

        tk.Frame(page, bg=BORDER, height=1).pack(fill="x", pady=16)
        self._simple_table(page, [
            ("Data utama", "File Excel presensi bulanan pada sheet Absent"),
            ("Pola yang dianalisis", "Pola presensi dari data harian yang sudah dibersihkan, dikodekan, dan diagregasi"),
            ("Metode", "K-Means Clustering dengan atribut presensi yang sudah dinormalisasi"),
            ("Evaluasi", "Elbow Method/WCSS, Silhouette Score, Calinski-Harabasz Index, dan Davies-Bouldin Index"),
        ], ("Bagian", "Keterangan"))

    def render_step_8(self):
        """Analisis karakteristik klaster berdasarkan centroid akhir yang didenormalisasi."""
        self._button(self.action_bar, "Export Analisis Klaster", self.export_cluster_analysis, GREEN).pack(side="right")
        page = tk.Frame(self.content, bg=APP_BG)
        page.pack(fill="both", expand=True, padx=22, pady=18)
        tk.Label(page, text="Analisis Centroid Akhir dan Interpretasi Klaster", bg=APP_BG, fg=TEXT,
                 font=("Trebuchet MS", 20, "bold")).pack(anchor="w")
        tk.Label(page,
                 text="Tahap ini membaca karakteristik setiap cluster dari centroid akhir. Karena K-Means dihitung memakai data normalisasi, centroid akhir dikembalikan ke skala sebelum Min-Max agar nilai atensi dan risiko dapat dianalisis secara lebih bermakna.",
                 bg=APP_BG, fg=MUTED, font=("Trebuchet MS", 10), wraplength=920,
                 justify="left").pack(anchor="w", pady=(2, 14))

        data = self._build_cluster_analysis_data()
        card = self._card(page, "Dasar analisis centroid akhir")
        self._info_box(card,
            "Centroid akhir adalah titik pusat setiap cluster. Pada K-Means, centroid menjadi wakil karakteristik cluster karena nilainya berasal dari rata-rata anggota cluster pada atribut yang digunakan. Denormalisasi dilakukan pada centroid akhir, bukan untuk clustering ulang, tetapi untuk membaca kembali pusat cluster pada skala sebelum Min-Max.",
            "Maksud denormalisasi centroid")
        self._simple_table(card, [
            ("Data normalisasi", "Dipakai untuk menghitung jarak K-Means dan membentuk cluster."),
            ("Centroid akhir normalisasi", "Pusat cluster hasil K-Means pada skala 0 sampai 1."),
            ("Centroid akhir denormalisasi", "Pusat cluster yang dikembalikan ke skala sebelum Min-Max dan dipakai sebagai dasar karakteristik cluster."),
            ("Data agregasi asli", "Dipakai sebagai pendukung interpretasi, misalnya rata-rata hadir, absen, izin/cuti, bulan buruk, dan bulan tidak muncul."),
        ], ("Bagian", "Fungsi"))
        self._simple_table(card, [
            ("Rumus denormalisasi centroid", "C_asli = C_norm × (X_max - X_min) + X_min", "Mengembalikan centroid dari skala normalisasi ke skala fitur sebelum Min-Max."),
            ("Dasar interpretasi", "Centroid denormalisasi", "Menentukan apakah cluster cenderung rendah, sedang, atau tinggi pada skor atensi dan risiko."),
        ], ("Konsep", "Rumus/Dasar", "Fungsi"))

        if data.get("empty"):
            tk.Label(card,
                     text="Data analisis belum tersedia. Jalankan tahap Clustering Final & Evaluasi terlebih dahulu, lalu buka kembali tahap ini.",
                     bg="white", fg=RED, font=("Trebuchet MS", 10, "bold"), wraplength=850,
                     justify="left").pack(anchor="w", padx=14, pady=12)
            return

        denorm_info = data.get("denorm_info", pd.DataFrame())
        if denorm_info is not None and not denorm_info.empty:
            self._responsive_table(card, denorm_info, list(denorm_info.columns),
                                   "Acuan denormalisasi centroid", [3, 3, 2, 2, 5])

        centroid_denorm = data.get("centroid_denormalized", pd.DataFrame())
        centroid_norm = data.get("centroid_normalized", pd.DataFrame())
        summary = data.get("summary", pd.DataFrame())
        interpretations = data.get("interpretations", [])

        result_card = self._card(page, "Centroid akhir sebagai dasar karakteristik cluster")
        self._responsive_table(result_card, centroid_denorm, list(centroid_denorm.columns),
                               "Centroid akhir setelah denormalisasi",
                               [1, 2, 2, 3, 5])

        try:
            if centroid_denorm is not None and not centroid_denorm.empty:
                plot_df = centroid_denorm.copy()
                x = list(range(len(plot_df)))
                labels = [f"Cluster {int(c)}" for c in plot_df["Cluster"].tolist()]
                fig = Figure(figsize=(9, 4.0), dpi=100)
                ax = fig.add_subplot(111)
                width = 0.35
                atensi = pd.to_numeric(plot_df.get("Centroid_Atensi_Denorm", 0), errors="coerce").fillna(0).tolist()
                risiko = pd.to_numeric(plot_df.get("Centroid_Risiko_Denorm", 0), errors="coerce").fillna(0).tolist()
                bars1 = ax.bar([i - width/2 for i in x], atensi, width, label="Centroid atensi")
                bars2 = ax.bar([i + width/2 for i in x], risiko, width, label="Centroid risiko")
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_ylabel("Nilai centroid sebelum Min-Max")
                ax.set_title("Centroid Akhir Denormalisasi per Cluster")
                ax.grid(axis="y", alpha=0.25)
                ax.legend()
                for bars in [bars1, bars2]:
                    for bar in bars:
                        h = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
                fig.tight_layout()
                self._embed_fig(result_card, fig)
        except Exception:
            pass

        self._info_box(result_card,
            "Tabel dan grafik di atas adalah pusat akhir setiap cluster setelah denormalisasi. Nilai centroid inilah yang menjadi dasar utama untuk menyebut cluster sebagai stabil, sedang/dipantau, atau perlu atensi. Data asli pada tabel berikutnya hanya berfungsi memperkuat penjelasan centroid.",
            "Cara membaca centroid")

        support_card = self._card(page, "Ringkasan pendukung dari data asli anggota cluster")
        self._responsive_table(support_card, summary, list(summary.columns),
                               "Ringkasan data asli/agregasi per cluster",
                               [1, 2, 3, 2, 2, 2, 2, 2, 2])
        self._info_box(support_card,
            "Ringkasan ini tidak menggantikan centroid akhir. Data asli dipakai untuk memperjelas makna centroid, misalnya cluster dengan centroid risiko tinggi biasanya didukung oleh rata-rata absen, izin/cuti, atau bulan buruk yang lebih tinggi.",
            "Posisi data asli")

        if interpretations:
            interp_card = self._card(page, "Interpretasi karakteristik cluster")
            for item in interpretations:
                self._info_box(interp_card, item.get("Analisis", ""), f"{item.get('Cluster', '')} - {item.get('Kategori', '')}")

        if centroid_norm is not None and not centroid_norm.empty:
            note_card = self._card(page, "Catatan teknis")
            self._responsive_table(note_card, centroid_norm, list(centroid_norm.columns),
                                   "Centroid akhir pada skala normalisasi 0-1", [1, 2, 2])
            self._info_box(note_card,
                "Centroid normalisasi ditampilkan hanya sebagai catatan teknis. Interpretasi utama tetap memakai centroid yang sudah didenormalisasi.",
                "Catatan")

    def _build_cluster_analysis_data(self):
        """Menyusun analisis cluster berbasis centroid akhir yang didenormalisasi."""
        dfc = fetch_table("hasil_klaster", self.base_dir)
        if dfc is None or dfc.empty or "Cluster" not in dfc.columns:
            return {"empty": True}

        work = dfc.copy()
        aggr = fetch_table("agregat_all", self.base_dir)
        raw = fetch_table("fitur_kmeans_raw", self.base_dir)
        norm = fetch_table("normalized_all", self.base_dir)

        def merge_add(left, right, wanted_cols):
            if right is None or right.empty:
                return left
            keys = [c for c in ["Name", "NRP"] if c in left.columns and c in right.columns]
            if not keys:
                return left
            cols = keys + [c for c in wanted_cols if c in right.columns and c not in left.columns]
            if len(cols) <= len(keys):
                return left
            return left.merge(right[cols].drop_duplicates(subset=keys), on=keys, how="left")

        aggr_cols = [
            "Departemen", "Level", "Global_Rata_Hadir", "Global_Rata_Absen",
            "Global_Total_Absen_Tanpa_Alasan", "Global_Rata_Absen_Tanpa_Alasan_Pct",
            "Global_Total_Izin_Cuti", "Global_Rata_Izin_Cuti_Pct",
            "Global_Total_Pulang_Awal", "Global_Std_Hadir", "Global_Std_Absen",
            "Jumlah_Bulan_Aktif", "Jumlah_Bulan_Buruk", "Jumlah_Bulan_Tidak_Muncul",
            "Indikasi_Tidak_Aktif", "Global_Skor_Presensi"
        ]
        work = merge_add(work, aggr, aggr_cols)

        if raw is not None and not raw.empty:
            raw_use = raw.copy().rename(columns={
                "Skor_Atensi_Khusus": "Atensi_Mentah",
                "Skor_Risiko_Presensi": "Risiko_Mentah",
                "Skor_Atensi_Transform": "Atensi_Transform",
                "Skor_Risiko_Transform": "Risiko_Transform",
            })
            work = merge_add(work, raw_use, ["Atensi_Mentah", "Risiko_Mentah", "Atensi_Transform", "Risiko_Transform"])

        if norm is not None and not norm.empty:
            norm_use = norm.copy().rename(columns={
                "Skor_Atensi_Khusus": "Atensi_0_1_Source",
                "Skor_Risiko_Presensi_Normalized": "Risiko_0_1_Source",
            })
            work = merge_add(work, norm_use, ["Atensi_0_1_Source", "Risiko_0_1_Source"])

        # Pastikan atribut input K-Means tersedia pada data hasil cluster.
        if "Skor_Atensi_Khusus" not in work.columns and "Atensi_0_1_Source" in work.columns:
            work["Skor_Atensi_Khusus"] = work["Atensi_0_1_Source"]
        if "Skor_Risiko_Presensi_Normalized" not in work.columns and "Risiko_0_1_Source" in work.columns:
            work["Skor_Risiko_Presensi_Normalized"] = work["Risiko_0_1_Source"]

        feature_map = [
            {
                "norm_col": "Skor_Atensi_Khusus",
                "raw_col": "Skor_Atensi_Transform",
                "work_raw_col": "Atensi_Transform",
                "norm_label": "Centroid_Atensi_0_1",
                "denorm_label": "Centroid_Atensi_Denorm",
                "desc": "Skor atensi khusus"
            },
            {
                "norm_col": "Skor_Risiko_Presensi_Normalized",
                "raw_col": "Skor_Risiko_Transform",
                "work_raw_col": "Risiko_Transform",
                "norm_label": "Centroid_Risiko_0_1",
                "denorm_label": "Centroid_Risiko_Denorm",
                "desc": "Skor risiko presensi"
            },
        ]

        def num(col, default=0.0):
            if col in work.columns:
                return pd.to_numeric(work[col], errors="coerce").fillna(default).astype(float)
            return pd.Series(default, index=work.index, dtype=float)

        defaults = {
            "Skor_Atensi_Khusus": 0.0,
            "Skor_Risiko_Presensi_Normalized": 0.0,
            "Global_Rata_Hadir": 0.0,
            "Global_Rata_Absen": 0.0,
            "Global_Total_Absen_Tanpa_Alasan": 0.0,
            "Global_Rata_Izin_Cuti_Pct": 0.0,
            "Jumlah_Bulan_Buruk": 0.0,
            "Jumlah_Bulan_Tidak_Muncul": 0.0,
            "Global_Skor_Presensi": 0.0,
        }
        for col, default in defaults.items():
            if col not in work.columns:
                work[col] = default
            work[col] = pd.to_numeric(work[col], errors="coerce").fillna(default).astype(float)
        work["Cluster"] = pd.to_numeric(work["Cluster"], errors="coerce").fillna(0).astype(int)

        input_cols = [m["norm_col"] for m in feature_map if m["norm_col"] in work.columns]
        if not input_cols:
            return {"empty": True}

        # Centroid akhir pada skala normalisasi: rata-rata atribut input per cluster.
        centroid_norm = work.groupby("Cluster")[input_cols].mean().reset_index()
        centroid_norm_display = centroid_norm.copy()
        rename_norm = {m["norm_col"]: m["norm_label"] for m in feature_map if m["norm_col"] in centroid_norm_display.columns}
        centroid_norm_display = centroid_norm_display.rename(columns=rename_norm)

        # Denormalisasi centroid akhir ke skala sebelum Min-Max.
        centroid_denorm = pd.DataFrame({"Cluster": centroid_norm["Cluster"]})
        denorm_rows = []
        for m in feature_map:
            norm_col = m["norm_col"]
            if norm_col not in centroid_norm.columns:
                continue
            raw_series = None
            if raw is not None and not raw.empty and m["raw_col"] in raw.columns:
                raw_series = pd.to_numeric(raw[m["raw_col"]], errors="coerce")
            elif m["work_raw_col"] in work.columns:
                raw_series = pd.to_numeric(work[m["work_raw_col"]], errors="coerce")

            if raw_series is not None and raw_series.notna().any():
                mn = float(raw_series.min())
                mx = float(raw_series.max())
                centroid_denorm[m["denorm_label"]] = pd.to_numeric(centroid_norm[norm_col], errors="coerce").fillna(0) * (mx - mn) + mn
                denorm_rows.append({
                    "Atribut_Centroid_Normalisasi": m["norm_col"],
                    "Skala_Dikembalikan": m["raw_col"],
                    "Nilai_Min": round(mn, 6),
                    "Nilai_Max": round(mx, 6),
                    "Fungsi": "Centroid denormalisasi untuk analisis karakteristik cluster"
                })
            else:
                centroid_denorm[m["denorm_label"]] = pd.to_numeric(centroid_norm[norm_col], errors="coerce").fillna(0)
                denorm_rows.append({
                    "Atribut_Centroid_Normalisasi": m["norm_col"],
                    "Skala_Dikembalikan": "Tidak tersedia; memakai skala normalisasi",
                    "Nilai_Min": 0.0,
                    "Nilai_Max": 1.0,
                    "Fungsi": "Fallback jika fitur sebelum Min-Max tidak tersedia"
                })

        # Kategori cluster ditentukan dari posisi centroid pada atribut input K-Means.
        norm_for_score = centroid_norm.copy()
        norm_for_score["Skor_Centroid"] = norm_for_score[input_cols].mean(axis=1)
        min_score = float(norm_for_score["Skor_Centroid"].min()) if not norm_for_score.empty else 0.0
        max_score = float(norm_for_score["Skor_Centroid"].max()) if not norm_for_score.empty else 0.0
        kategori_map = {}
        for _, r in norm_for_score.iterrows():
            score = float(r["Skor_Centroid"])
            cl = int(r["Cluster"])
            if len(norm_for_score) == 1:
                kategori_map[cl] = "Pola presensi tunggal"
            elif abs(score - min_score) < 1e-12:
                kategori_map[cl] = "Pola presensi stabil"
            elif abs(score - max_score) < 1e-12:
                kategori_map[cl] = "Pola presensi perlu atensi"
            else:
                kategori_map[cl] = "Pola presensi sedang/dipantau"
        centroid_denorm["Kategori_Cluster"] = centroid_denorm["Cluster"].map(kategori_map)
        centroid_norm_display["Skor_Centroid_0_1"] = norm_for_score["Skor_Centroid"].round(6)

        support = work.groupby("Cluster").agg(
            Jumlah_Karyawan=("Name", "count"),
            Rata_Hadir=("Global_Rata_Hadir", "mean"),
            Rata_Absen=("Global_Rata_Absen", "mean"),
            Total_Alpa=("Global_Total_Absen_Tanpa_Alasan", "mean"),
            Izin_Cuti_Pct=("Global_Rata_Izin_Cuti_Pct", "mean"),
            Bulan_Buruk=("Jumlah_Bulan_Buruk", "mean"),
            Bulan_Tidak_Muncul=("Jumlah_Bulan_Tidak_Muncul", "mean"),
        ).reset_index()
        summary = centroid_denorm.merge(support, on="Cluster", how="left")
        summary["Kategori_Cluster"] = summary["Cluster"].map(kategori_map)

        overall = {
            "hadir": float(work["Global_Rata_Hadir"].mean()),
            "absen": float(work["Global_Rata_Absen"].mean()),
            "alpa": float(work["Global_Total_Absen_Tanpa_Alasan"].mean()),
            "izin": float(work["Global_Rata_Izin_Cuti_Pct"].mean()),
        }

        def posisi(nilai, rata):
            nilai = float(nilai); rata = float(rata)
            if abs(nilai - rata) < 1e-9:
                return "sama"
            return "lebih tinggi" if nilai > rata else "lebih rendah"

        interpretations = []
        for _, r in summary.sort_values("Cluster").iterrows():
            kategori = r.get("Kategori_Cluster", "")
            if kategori == "Pola presensi stabil":
                makna = "Centroid atensi dan risiko berada pada posisi paling rendah, sehingga cluster ini dapat dibaca sebagai kelompok presensi relatif stabil."
            elif kategori == "Pola presensi perlu atensi":
                makna = "Centroid atensi dan risiko berada pada posisi paling tinggi, sehingga cluster ini menjadi kelompok yang perlu diprioritaskan untuk pemantauan."
            else:
                makna = "Centroid berada di antara cluster stabil dan cluster perlu atensi, sehingga cluster ini dapat dipantau secara berkala."

            at_den = float(r.get("Centroid_Atensi_Denorm", 0.0))
            ri_den = float(r.get("Centroid_Risiko_Denorm", 0.0))
            hadir_pos = posisi(r.get("Rata_Hadir", 0.0), overall["hadir"])
            absen_pos = posisi(r.get("Rata_Absen", 0.0), overall["absen"])
            izin_pos = posisi(r.get("Izin_Cuti_Pct", 0.0), overall["izin"])
            interpretations.append({
                "Cluster": f"Cluster {int(r['Cluster'])}",
                "Kategori": kategori,
                "Analisis": (
                    f"Centroid denormalisasi cluster ini memiliki nilai atensi {at_den:.3f} dan risiko {ri_den:.3f}. {makna} "
                    f"Sebagai pendukung, cluster ini berisi {int(r.get('Jumlah_Karyawan', 0))} karyawan, "
                    f"rata-rata hadir {float(r.get('Rata_Hadir', 0.0)):.2f} hari/bulan ({hadir_pos} dari rata-rata keseluruhan), "
                    f"rata-rata absen {float(r.get('Rata_Absen', 0.0)):.2f} hari/bulan ({absen_pos}), "
                    f"dan izin/cuti {float(r.get('Izin_Cuti_Pct', 0.0)):.3f} ({izin_pos})."
                )
            })

        # Ringkas angka untuk GUI.
        for df in [centroid_norm_display, centroid_denorm, summary]:
            for c in df.columns:
                if c not in ["Kategori_Cluster"]:
                    converted = pd.to_numeric(df[c], errors="coerce")
                    if converted.notna().any():
                        df[c] = converted.round(3)

        summary_cols = [c for c in [
            "Cluster", "Jumlah_Karyawan", "Kategori_Cluster",
            "Centroid_Atensi_Denorm", "Centroid_Risiko_Denorm",
            "Rata_Hadir", "Rata_Absen", "Izin_Cuti_Pct", "Bulan_Buruk", "Bulan_Tidak_Muncul"
        ] if c in summary.columns]
        summary = summary[summary_cols]

        detail_cols = [c for c in [
            "Cluster", "Name", "NRP", "Departemen", "Level",
            "Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized",
            "Global_Rata_Hadir", "Global_Rata_Absen", "Global_Total_Absen_Tanpa_Alasan",
            "Global_Rata_Izin_Cuti_Pct", "Jumlah_Bulan_Buruk", "Jumlah_Bulan_Tidak_Muncul"
        ] if c in work.columns]
        detail = work[detail_cols].copy()
        detail = detail.rename(columns={
            "Name": "Nama",
            "Skor_Atensi_Khusus": "Atensi_0_1",
            "Skor_Risiko_Presensi_Normalized": "Risiko_0_1",
            "Global_Rata_Hadir": "Rata_Hadir",
            "Global_Rata_Absen": "Rata_Absen",
            "Global_Total_Absen_Tanpa_Alasan": "Total_Alpa",
            "Global_Rata_Izin_Cuti_Pct": "Izin_Cuti_Pct",
            "Jumlah_Bulan_Buruk": "Bulan_Buruk",
            "Jumlah_Bulan_Tidak_Muncul": "Bulan_Tidak_Muncul",
        })
        for c in detail.columns:
            if c not in ["Nama", "NRP", "Departemen", "Level"]:
                converted = pd.to_numeric(detail[c], errors="coerce")
                if converted.notna().any():
                    detail[c] = converted.round(3)
        if "Cluster" in detail.columns:
            detail = detail.sort_values(["Cluster"] + (["Risiko_0_1"] if "Risiko_0_1" in detail.columns else []), ascending=[True, False] if "Risiko_0_1" in detail.columns else [True])

        return {
            "empty": False,
            "centroid_normalized": centroid_norm_display,
            "centroid_denormalized": centroid_denorm,
            "summary": summary,
            "detail": detail,
            "denorm_info": pd.DataFrame(denorm_rows),
            "interpretations": interpretations,
            "work": work,
        }

    def export_cluster_analysis(self):
        """Menyimpan hasil analisis dan interpretasi cluster ke file Excel."""
        try:
            data = self._build_cluster_analysis_data()
            if data.get("empty"):
                messagebox.showwarning("Belum ada data", "Jalankan Clustering Final & Evaluasi terlebih dahulu sebelum export analisis cluster.")
                return
            out_dir = Path(self.base_dir) / "output_analisis_cluster"
            out_dir.mkdir(exist_ok=True)
            out_path = out_dir / "Analisis_dan_Interpretasi_Klaster.xlsx"
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                data.get("centroid_denormalized", pd.DataFrame()).to_excel(writer, sheet_name="Centroid_Denormalisasi", index=False)
                data.get("centroid_normalized", pd.DataFrame()).to_excel(writer, sheet_name="Centroid_Normalisasi", index=False)
                data.get("summary", pd.DataFrame()).to_excel(writer, sheet_name="Ringkasan_Pendukung", index=False)
                pd.DataFrame(data.get("interpretations", [])).to_excel(writer, sheet_name="Interpretasi", index=False)
                data.get("detail", pd.DataFrame()).to_excel(writer, sheet_name="Detail_Karyawan", index=False)
                data.get("denorm_info", pd.DataFrame()).to_excel(writer, sheet_name="Acuan_Denormalisasi", index=False)
                for sheet in writer.sheets.values():
                    for col_cells in sheet.columns:
                        max_len = 0
                        col_letter = col_cells[0].column_letter
                        for cell in col_cells:
                            try:
                                max_len = max(max_len, len(str(cell.value)) if cell.value is not None else 0)
                            except Exception:
                                pass
                        sheet.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 55)
                    sheet.freeze_panes = "A2"
            messagebox.showinfo("Export berhasil", f"File analisis cluster berhasil disimpan:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Export gagal", f"Gagal menyimpan file analisis cluster:\n{e}")

    def export_manual_comparison(self):
        """Menyimpan tabel pembuktian manual vs otomatis ke file Excel."""
        try:
            calc = self._build_kmeans_manual_distance_table()
            if calc.get("empty"):
                messagebox.showwarning("Belum ada data", "Jalankan Clustering K-Means terlebih dahulu sebelum export perbandingan.")
                return
            out_dir = Path(self.base_dir) / "output_perbandingan"
            out_dir.mkdir(exist_ok=True)
            out_path = out_dir / "Perbandingan_KMeans_Otomatis_vs_Manual.xlsx"

            info_rows = []
            for k, v in calc.get("info", {}).items():
                info_rows.append({"Keterangan": str(k), "Nilai": str(v)})
            info_rows.append({"Keterangan": "Rumus kecocokan", "Nilai": "Jumlah data berstatus Sama / Jumlah seluruh data × 100%"})
            info_rows.append({"Keterangan": "Rumus Euclidean", "Nilai": "d(x,c)=sqrt(sum((xi-ci)^2))"})

            dist_export = calc.get("distances", pd.DataFrame()).copy()
            ordered_distance_cols = [c for c in calc.get("distance_cols", []) if c in dist_export.columns]
            if ordered_distance_cols:
                extra_cols = [c for c in dist_export.columns if c not in ordered_distance_cols]
                dist_export = dist_export[ordered_distance_cols + extra_cols]

            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                pd.DataFrame(info_rows).to_excel(writer, sheet_name="Ringkasan", index=False)
                calc.get("centroids", pd.DataFrame()).to_excel(writer, sheet_name="Centroid", index=False)
                dist_export.to_excel(writer, sheet_name="Perbandingan_Jarak", index=False)
                calc.get("example_components", pd.DataFrame()).to_excel(writer, sheet_name="Contoh_Rumus", index=False)

                # Rapikan lebar kolom sederhana agar file export langsung mudah dibaca.
                for sheet in writer.sheets.values():
                    for col_cells in sheet.columns:
                        max_len = 0
                        col_letter = col_cells[0].column_letter
                        for cell in col_cells:
                            try:
                                max_len = max(max_len, len(str(cell.value)) if cell.value is not None else 0)
                            except Exception:
                                pass
                        sheet.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 45)
                    sheet.freeze_panes = "A2"

            messagebox.showinfo("Export berhasil", f"File perbandingan berhasil disimpan:\n{out_path}")
        except Exception as e:
            messagebox.showerror("Export gagal", f"Gagal menyimpan file perbandingan:\n{e}")

    def _build_kmeans_manual_distance_table(self):
        """Membangun tabel perhitungan manual jarak Euclidean dari hasil cluster.

        Data diambil dari tabel hasil_klaster. Fitur numerik dibuat ulang memakai fungsi
        _prepare_numeric yang sama dengan proses K-Means, lalu centroid dihitung sebagai
        rata-rata anggota cluster.
        """
        dfc = fetch_table("hasil_klaster", self.base_dir)
        if dfc is None or dfc.empty or "Cluster" not in dfc.columns:
            return {"empty": True}
        try:
            X = _prepare_numeric(dfc).reset_index(drop=True)
        except Exception:
            X = pd.DataFrame()
        if X.empty:
            return {"empty": True}

        work = dfc.reset_index(drop=True).copy()
        labels = pd.to_numeric(work["Cluster"], errors="coerce").fillna(0).astype(int)
        clusters = sorted(labels.unique().tolist())
        name_col = "Name" if "Name" in work.columns else ("Nama" if "Nama" in work.columns else None)

        # centroid final berdasarkan anggota cluster yang tersimpan
        centers = {}
        for c in clusters:
            centers[c] = X.loc[labels == c].mean(axis=0)

        centroid_rows = []
        feature_cols = list(X.columns)
        shown_features = feature_cols[:6]
        for c in clusters:
            row = {"Cluster": int(c)}
            for f in shown_features:
                row[f] = round(float(centers[c].get(f, 0.0)), 4)
            centroid_rows.append(row)
        centroid_df = pd.DataFrame(centroid_rows)
        centroid_cols = list(centroid_df.columns)

        # Hitung jarak manual tiap data ke centroid.
        rows = []
        for i, x in X.iterrows():
            dists = {}
            for c in clusters:
                dists[c] = float(((x - centers[c]) ** 2).sum() ** 0.5)
            manual_cluster = int(min(dists, key=dists.get))
            auto_cluster = int(labels.iloc[i])
            row = {
                "Nama": str(work.iloc[i].get(name_col, f"Data {i+1}")) if name_col else f"Data {i+1}",
                "Cluster_Otomatis": auto_cluster,
                "Cluster_Manual": manual_cluster,
                "Jarak_Terdekat": round(float(dists[manual_cluster]), 4),
                "Status": "Sama" if manual_cluster == auto_cluster else "Berbeda",
            }
            for c in clusters:
                row[f"Jarak_C{c}"] = round(float(dists[c]), 4)
            rows.append(row)
        dist_df = pd.DataFrame(rows)
        distance_cols = ["Nama", "Cluster_Otomatis", "Cluster_Manual"] + [f"Jarak_C{c}" for c in clusters] + ["Jarak_Terdekat", "Status"]

        cocok = int((dist_df["Status"] == "Sama").sum()) if not dist_df.empty else 0
        pct = cocok / len(dist_df) * 100 if len(dist_df) else 0
        info = {
            "n_data": len(dist_df),
            "n_cluster": len(clusters),
            "n_fitur": len(feature_cols),
            "fitur": ", ".join(feature_cols[:8]) + (" ..." if len(feature_cols) > 8 else ""),
            "cocok": f"{cocok} dari {len(dist_df)} data ({pct:.1f}%)",
        }

        # Contoh rincian komponen rumus untuk satu data yang cocok jika ada.
        example_components = pd.DataFrame()
        example_text = ""
        if len(dist_df):
            pick_idx = 0
            same_idx = dist_df.index[dist_df["Status"] == "Sama"].tolist()
            if same_idx:
                pick_idx = same_idx[0]
            x = X.iloc[pick_idx]
            c_auto = int(labels.iloc[pick_idx])
            name = dist_df.iloc[pick_idx]["Nama"]
            comp_rows = []
            for f in shown_features:
                nilai_data = float(x.get(f, 0.0))
                nilai_centroid = float(centers[c_auto].get(f, 0.0))
                selisih = nilai_data - nilai_centroid
                comp_rows.append({
                    "Fitur": f,
                    "Nilai_Data": round(nilai_data, 4),
                    "Centroid_C" + str(c_auto): round(nilai_centroid, 4),
                    "Selisih": round(selisih, 4),
                    "Selisih_Kuadrat": round(selisih ** 2, 6),
                })
            example_components = pd.DataFrame(comp_rows)
            dist_val = float(dist_df.iloc[pick_idx].get(f"Jarak_C{c_auto}", 0.0))
            example_text = (
                f"Contoh pada karyawan {name}: setiap nilai fitur dikurangi nilai centroid Cluster {c_auto}, "
                f"lalu selisihnya dikuadratkan dan dijumlahkan. Akar dari jumlah kuadrat tersebut menghasilkan jarak sekitar {dist_val:.4f}. "
                f"Karena jarak terdekatnya ke Cluster {c_auto}, maka hasil manual membaca karyawan tersebut masuk Cluster {c_auto}, sama seperti hasil otomatis program."
            )

        return {
            "empty": False,
            "info": info,
            "centroids": centroid_df,
            "centroid_cols": centroid_cols,
            "distances": dist_df,
            "distance_cols": distance_cols,
            "example_components": example_components,
            "example_text": example_text,
        }

    def _responsive_table(self, parent, df, cols, title, weights=None):
        """Tabel khusus Step 8 yang tidak melebar ke samping.
        Isi sel di-wrap, jadi tidak perlu horizontal scroll dan tidak tertutup sidebar.
        """
        tk.Label(parent, text=title, bg="white", fg=TEXT, font=("Trebuchet MS", 11, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
        if df is None or df.empty:
            tk.Label(parent, text="Data belum tersedia.", bg="white", fg=MUTED, font=("Trebuchet MS", 9)).pack(anchor="w", padx=14, pady=6)
            return
        cols = [c for c in cols if c in df.columns]
        if not cols:
            return
        # Pastikan jumlah bobot selalu sama dengan jumlah kolom agar tabel tidak error
        # walaupun jumlah cluster/kolom jarak berubah-ubah.
        weights = list(weights or [])
        if len(weights) < len(cols):
            weights.extend([1] * (len(cols) - len(weights)))
        elif len(weights) > len(cols):
            weights = weights[:len(cols)]

        wrap = tk.Frame(parent, bg="white", highlightthickness=1, highlightbackground=BORDER)
        wrap.pack(fill="x", expand=False, padx=14, pady=8)
        for i, w in enumerate(weights):
            wrap.grid_columnconfigure(i, weight=max(1, int(w)))
        for i, c in enumerate(cols):
            w = weights[i] if i < len(weights) else 1
            tk.Label(wrap, text=c.replace("_", " "), bg="#f8fafc", fg=TEXT,
                     font=("Trebuchet MS", 9, "bold"), anchor="w", justify="left",
                     padx=8, pady=7, wraplength=max(80, w * 70)).grid(row=0, column=i, sticky="nsew")
        show = df[cols].head(30).copy()
        for r_idx, (_, row) in enumerate(show.iterrows(), start=1):
            bg = "#ffffff" if r_idx % 2 else "#f8fafc"
            for c_idx, c in enumerate(cols):
                w = weights[c_idx] if c_idx < len(weights) else 1
                txt = str(row.get(c, ""))
                msg = tk.Message(wrap, text=txt, bg=bg, fg=TEXT, font=("Trebuchet MS", 9),
                                 width=max(80, w * 85), justify="left")
                msg.grid(row=r_idx, column=c_idx, sticky="nsew", padx=8, pady=5)
                def _resize(event, widget=msg):
                    widget.configure(width=max(70, event.width - 16))
                msg.bind("<Configure>", _resize)

        if len(df) > len(show):
            tk.Label(parent,
                     text=f"Catatan: tabel menampilkan {len(show)} dari {len(df)} baris agar halaman tetap rapi.",
                     bg="white", fg=MUTED, font=("Trebuchet MS", 8), justify="left").pack(anchor="w", padx=14, pady=(0, 8))



    def selected_file_paths(self):
        """Ambil hanya file yang dicentang di Data Acquisition."""
        if not hasattr(self, "file_vars"):
            self.file_vars = {str(f): tk.BooleanVar(value=True) for f in self.selected_files}
        return [f for f in self.selected_files if self.file_vars.get(str(f), tk.BooleanVar(value=False)).get()]

    def set_all_file_selection(self, value):
        for f in self.selected_files:
            if str(f) not in self.file_vars:
                self.file_vars[str(f)] = tk.BooleanVar(value=value)
            self.file_vars[str(f)].set(value)
        self.refresh_status()
        self.show_step(1)

    def render_step_1(self):
        self._button(self.action_bar, "Import File Dicentang", self.process_import, BLUE).pack(side="right")
        self._button(self.action_bar, "Pilih Semua", lambda: self.set_all_file_selection(True), GREEN).pack(side="right", padx=(0, 8))
        self._button(self.action_bar, "Kosongkan", lambda: self.set_all_file_selection(False), RED).pack(side="right", padx=(0, 8))
        card = self._card(self.content, "Data Acquisition - Pilih Bulan/Data")
        tk.Label(card, text="File Excel absensi otomatis muncul dari root project, folder data/, atau folder Absensi/. Centang bulan/file yang ingin dipakai, lalu klik Import File Dicentang. Jadi dosen bisa menjalankan 5 bulan saja, 3 bulan saja, atau semua bulan sesuai kebutuhan.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=760, justify="left").pack(anchor="w", padx=14, pady=6)
        if not self.selected_files:
            tk.Label(card, text="Belum ada file Excel terdeteksi. Letakkan file .xlsx di folder Absensi/ atau klik Pilih File di sidebar.", bg="white", fg=RED, font=("Trebuchet MS", 10, "bold"), wraplength=760, justify="left").pack(anchor="w", padx=14, pady=8)
        else:
            list_frame = tk.Frame(card, bg="white")
            list_frame.pack(fill="x", padx=14, pady=8)
            tk.Label(list_frame, text="Centang file yang akan dimasukkan ke database:", bg="white", fg=TEXT, font=("Trebuchet MS", 10, "bold")).pack(anchor="w", pady=(0, 6))
            for i, f in enumerate(self.selected_files, start=1):
                self.file_vars.setdefault(str(f), tk.BooleanVar(value=True))
                row = tk.Frame(list_frame, bg="#f8fafc", highlightthickness=1, highlightbackground="#e2e8f0")
                row.pack(fill="x", pady=3)
                def _toggle_file(path=str(f)):
                    self.file_vars[path].set(not self.file_vars[path].get())
                    self.refresh_status()
                    self.show_step(1)
                is_on = self.file_vars[str(f)].get()
                chip_text = "Dipakai" if is_on else "Lewati"
                chip_bg = "#0ea5e9" if is_on else "#94a3b8"
                chip = tk.Button(row, text=chip_text, command=_toggle_file, bg=chip_bg, fg="white",
                                 activebackground=chip_bg, activeforeground="white", relief="flat",
                                 cursor="hand2", width=8, font=("Trebuchet MS", 8, "bold"))
                chip.pack(side="left", padx=8, pady=6)
                name_lbl = tk.Label(row, text=f"{i}. {Path(f).name}", bg="#f8fafc", fg=TEXT,
                                    font=("Trebuchet MS", 9, "bold"), anchor="w", justify="left", wraplength=620)
                name_lbl.pack(side="left", fill="x", expand=True, pady=7)
                tk.Label(row, text="sheet Absent", bg="#f8fafc", fg=MUTED, font=("Trebuchet MS", 8)).pack(side="right", padx=10)
        log = self.log_box(card)
        self.write_log(log, f"Database target: {db_path(self.base_dir)}")
        self.write_log(log, f"File terdeteksi: {len(self.selected_files)} | File dicentang: {len(self.selected_file_paths())}")
        self.write_log(log, "Pipeline tidak dijalankan otomatis. Silakan pilih bulan/file dulu, lalu klik Import File Dicentang.")

    def process_import(self):
        if self.import_busy:
            messagebox.showinfo("Proses berjalan", "Import database masih berjalan. Tunggu sampai selesai dulu ya.")
            return
        self.show_step(1)
        card = self.content.winfo_children()[-1]
        log = self.log_box(card)
        self.import_busy = True
        self.write_log(log, "Mulai import database... Jangan pindah step dulu sampai notifikasi selesai muncul.")
        def task():
            files = self.selected_file_paths()
            if not files:
                raise ValueError("Belum ada file yang dicentang. Pilih minimal 1 file/bulan dulu.")
            messages = import_files_to_database(files, self.base_dir, reset=True)
            raw = fetch_table("raw_all", self.base_dir)
            if raw.empty:
                detail = "\n".join(str(x) for x in messages[-8:]) if messages else "Tidak ada file yang berhasil dibaca."
                raise ValueError("Import selesai, tetapi raw_all masih kosong. Cek apakah file Excel benar-benar punya sheet Absent dan format kolomnya sesuai. Detail:\n" + detail)
            messages.append(f"[OK] Database raw_all siap: {len(raw)} baris.")
            return messages
        def after(result, err):
            self.import_busy = False
            if err:
                self.write_log(log, f"ERROR: {err}")
                messagebox.showerror("Gagal", str(err))
                self.refresh_status()
                return
            for line in result:
                self.write_log(log, line)
            self.refresh_status()
            messagebox.showinfo("Selesai", "Data berhasil di-import. Sekarang boleh lanjut ke Step 2 Data Cleaning.")
            self.show_step(2)
        self.run_thread(task, after)

    def render_step_2(self):
        self._button(self.action_bar, "Jalankan Cleaning", self.process_cleaning, GREEN).pack(side="right")
        card = self._card(self.content, "Data Cleaning")
        tk.Label(card, text="Tahap ini membersihkan data harian mentah sebelum masuk encoding dan agregasi. Data mentah masih berisi baris karyawan valid dan baris non-karyawan dari format laporan Excel, sehingga perlu dipilah terlebih dahulu.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=800, justify="left").pack(anchor="w", padx=14, pady=6)
        self._simple_table(card, [
            ("Missing data", "Dipakai", "Baris tanpa nama, tanpa NRP, atau tanpa identitas utama tidak digunakan karena tidak dapat dikaitkan dengan karyawan tertentu."),
            ("Invalid/incorrect data", "Dipakai", "Baris header, baris rekap, atau baris yang terbaca sebagai status presensi tetapi bukan karyawan dikeluarkan dari data analisis."),
            ("Irrelevant data", "Dipakai", "Baris yang bukan objek analisis karyawan tidak digunakan. Kode presensi seperti OFF/PH tetap dipertahankan sampai encoding, lalu ditandai tidak dihitung sebagai hari kerja efektif."),
            ("Duplicate data", "Dipakai", "Jika ada data karyawan yang sama pada bulan dan tanggal yang sama, hanya satu baris yang dipertahankan."),
            ("Outlier", "Dipertahankan", "Nilai presensi ekstrem tetap dipakai karena dapat menunjukkan pola risiko presensi yang memang perlu dianalisis pada proses clustering."),
        ], ("Jenis data cleaning", "Status", "Penerapan pada program"))
        self._info_box(card, "Data sebelum cleaning memang dapat menampilkan NRP kosong karena tabel tersebut masih data mentah dari Excel dan masih memuat baris non-karyawan. Setelah cleaning, baris yang valid dipertahankan sehingga kolom NRP dan nama karyawan menjadi terisi. Jadi bukan kebalik, tetapi menunjukkan perubahan dari data mentah menjadi data valid.", "Cara membaca sebelum dan sesudah cleaning")
        self._preview_table(card, fetch_table("cleaning_summary", self.base_dir), "Ringkasan sebelum dan sesudah cleaning")
        self._preview_table(card, fetch_table("cleaning_log", self.base_dir), "Alasan data dipertahankan atau dibuang")
        self._preview_table(card, self._cleaning_raw_preview(), "Sebelum cleaning: contoh data mentah dari raw_daily_all")
        self._preview_table(card, fetch_table("cleaned_daily_all", self.base_dir), "Sesudah cleaning: data harian valid")

    def process_cleaning(self):
        try:
            if self.import_busy:
                messagebox.showinfo("Import belum selesai", "Tunggu proses Data Acquisition selesai dulu, baru jalankan Cleaning.")
                return
            raw = fetch_table("raw_all", self.base_dir)
            if raw.empty:
                messagebox.showerror("Gagal", "Data raw belum ada. Klik Step 1 Data Acquisition, centang file/bulan, lalu klik Import File Dicentang sampai muncul notifikasi selesai.")
                return
            df = clean_database(self.base_dir)
            messagebox.showinfo("Selesai", f"Cleaning selesai: {len(df)} baris harian valid.")
            self.show_step(2)
        except Exception as e: messagebox.showerror("Gagal", str(e))

    def render_step_3(self):
        self._button(self.action_bar, "Jalankan Encoding, Agregasi, dan Fitur", self.process_aggregate, ORANGE).pack(side="right")

        enc = self._card(self.content, "A. Encoding Kode Presensi")
        tk.Label(enc, text="Encoding mengubah kode presensi harian menjadi kategori dan nilai numerik. Tahap ini hanya mengubah bentuk data agar dapat dihitung, belum merangkum data per karyawan.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=6)
        self._simple_table(enc, [
            ("1", "D / D. / DS / DH", "1.00", "Hadir atau aktivitas kerja. DS = hadir on site, DH = hadir di Head Office. Kode D. diperlakukan sama seperti D karena muncul pada dataset."),
            ("2", "OTD", "1.00", "Overtime atau penugasan kerja tambahan yang tetap dihitung sebagai aktivitas kerja."),
            ("3", "D+ termasuk D+1, D+3, DH+7, DH+3,5", "1.00", "Hadir dan melebihi jam kerja. Angka setelah tanda + disimpan sebagai Selisih_Jam lembur."),
            ("4", "D- termasuk D-1, D-2, D-0,75, D-2,5", "0.85", "Hadir tetapi pulang sebelum akhir shift. Angka setelah tanda - disimpan sebagai Selisih_Jam pulang awal."),
            ("5", "RD", "0.90", "Kerja reguler atau aktivitas kerja tertentu; berdasarkan klarifikasi mitra dihitung mendekati jam reguler."),
            ("6", "P", "0.50", "Izin resmi."),
            ("7", "PN", "0.40", "Izin tidak resmi."),
            ("8", "AL / FB", "0.50", "Izin, cuti, atau sakit dengan keterangan yang muncul pada dataset."),
            ("9", "A / Alpa / Alpha / M", "0.00", "Absen tanpa alasan atau mangkir. Kategori ini tetap ditampilkan sebagai aturan encoding walaupun pada dataset valid jumlahnya 0."),
            ("10", "OFF / PH / kosong", "Tidak dihitung", "Bukan hari kerja efektif dalam perhitungan presensi."),
        ], ("No", "Kode Presensi/Aturan Encoding", "Nilai", "Makna"))
        self._info_box(enc, "Tabel encoding utama menampilkan kode presensi yang muncul pada data valid serta aturan penting yang digunakan dalam perhitungan, termasuk kategori absen tanpa alasan. Pada dataset valid yang dianalisis, kode A/Alpa/M tidak muncul, sehingga jumlah aktualnya 0 pada tabel hasil encoding. Program tetap memiliki aturan cadangan untuk kode lain seperti N, RN, OTN, NSN, N+, N-, SO, SD, I, S, C, B, Standby, dan 0 apabila kode tersebut ditemukan pada data presensi lain.", "Rumus/pemetaan encoding")
        self._preview_table(enc, fetch_table("encoding_before", self.base_dir), "Sebelum encoding: kode presensi asli")
        self._preview_table(enc, fetch_table("encoding_after", self.base_dir), "Sesudah encoding: kode standar, kategori, nilai numerik, dan keterangan jam")
        unk = fetch_table("encoding_unknown_codes", self.base_dir)
        if not unk.empty:
            self._preview_table(enc, unk, "Kode presensi belum dikenali dan perlu konfirmasi")
            self._info_box(enc, "Kode pada tabel ini tidak otomatis dianggap hadir atau absen karena belum tercantum pada daftar keterangan presensi. Kode tersebut ditampilkan agar proses encoding tetap transparan dan tidak menebak makna data.", "Catatan kode belum dikenali")

        ag = self._card(self.content, "B. Agregasi Data Presensi")
        tk.Label(ag, text="Agregasi merangkum data harian yang sudah diencoding menjadi fitur bulanan dan fitur global per karyawan. Tahap ini berbeda dari encoding karena sudah menghitung total, rata-rata, persentase, variasi, serta indikator presensi.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=6)
        self._simple_table(ag, [
            ("Total_Hadir", "Jumlah hari dengan kode hadir atau aktivitas kerja, termasuk DS, DH, RD/RN, training, lembur, dan hadir pulang awal."),
            ("Total_Absent", "Jumlah hari kerja efektif dengan nilai encoding < 0,90. Kolom ini berarti presensi tidak penuh/bernilai rendah, bukan khusus alpa."),
            ("Absen_Tanpa_Alasan", "Jumlah kode A/M/Alpa."),
            ("Hari_Kerja_Efektif", "Jumlah hari yang memiliki Nilai_Encoding dan dihitung sebagai hari kerja."),
            ("Hadir_Aktivitas_Pct", "Total_Hadir / Hari_Kerja_Efektif. Nama ini dipakai agar tidak rancu dengan hadir penuh, karena kode pulang awal tetap termasuk hadir/aktivitas kerja."),
            ("Absent_Pct", "Total_Absent / Hari_Kerja_Efektif."),
            ("Izin_Cuti_Pct", "Izin_Cuti / Hari_Kerja_Efektif."),
            ("Lembur_Plus_Count", "Jumlah kode D+ atau N+ setelah encoding."),
            ("Pulang_Awal_Count", "Jumlah kode D- atau N- setelah encoding."),
            ("Avg_Nilai", "Jumlah Nilai_Encoding / Hari_Kerja_Efektif."),
        ], ("Fitur agregasi", "Rumus atau cara hitung"))
        self._info_box(ag, "Istilah Total_Absent pada program tidak berarti alpa saja. Total_Absent adalah jumlah hari kerja efektif dengan nilai encoding di bawah 0,90, sehingga dapat mencakup izin tidak resmi, izin/cuti/sakit, absen tanpa alasan, atau pulang lebih awal sesuai nilai encoding. Untuk absen tanpa alasan murni, program memakai kolom Absen_Tanpa_Alasan.", "Batasan istilah Total_Absent")
        self._info_box(ag, "Rumus persentase umum yang digunakan: Persentase = jumlah kategori tertentu / Hari_Kerja_Efektif. Rumus rata-rata nilai presensi: Avg_Nilai = ΣNilai_Encoding / Hari_Kerja_Efektif. Data global kemudian dihitung dari gabungan bulan yang dipilih.", "Rumus agregasi")
        self._preview_table(ag, fetch_table("encoded_daily_all", self.base_dir), "Sebelum agregasi: data harian hasil encoding")
        self._preview_table(ag, fetch_table("agregat_bulanan", self.base_dir), "Sesudah agregasi bulanan")
        self._preview_table(ag, self._agregat_wide_monthly_view(), "Rekap bulanan format lebar per karyawan")
        self._preview_table(ag, self._agregat_global_summary_view(), "Ringkasan global per karyawan untuk fitur klasterisasi")
        self._info_box(ag, "Agregasi global pada database tetap menyimpan rekap setiap bulan dalam format lebar agar asal perhitungan bisa ditelusuri. Pada dashboard, bagian tersebut dipisahkan dari ringkasan global supaya tidak membingungkan: rekap bulanan menunjukkan nilai Januari sampai September, sedangkan ringkasan global menunjukkan rata-rata, variasi, jumlah bulan buruk, dan skor yang menjadi dasar pembentukan fitur klasterisasi.", "Cara membaca agregasi global")
        self._info_box(ag, "Semua karyawan valid tetap dipertahankan. Jika karyawan hanya muncul pada sebagian bulan, kondisi itu tidak dihapus, tetapi dicatat pada Jumlah_Bulan_Tidak_Muncul dan Indikasi_Tidak_Aktif agar tetap terbaca sebagai pola presensi.", "Catatan kelengkapan data")

        fitur = self._card(self.content, "C. Pembentukan Fitur Klasterisasi")
        tk.Label(fitur, text="Setelah agregasi selesai, data ringkasan presensi digunakan untuk membentuk fitur khusus yang akan menjadi input K-Means. Tahap ini menjembatani agregasi dan normalisasi, sehingga fitur klasterisasi tidak muncul tiba-tiba pada tahap normalisasi.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=6)
        self._info_box(fitur, "Alur fitur: hasil agregasi bulanan/global -> pembentukan Skor Atensi Khusus dan Skor Risiko Presensi -> transformasi penyeimbang -> normalisasi Min-Max -> K-Means. Agregasi menghasilkan bahan ringkasan, sedangkan pembentukan fitur memilih komponen yang relevan agar input K-Means tetap ringkas dan dapat dijelaskan.", "Posisi pembentukan fitur")
        self._responsive_table(fitur, pd.DataFrame([
            {
                "Atribut": "Skor_Atensi_Khusus",
                "Sumber dari agregasi": "Global_Rata_Absen, Global_Rata_Izin_Cuti_Pct, Global_Total_Pulang_Awal, Jumlah_Bulan_Buruk, Jumlah_Bulan_Tidak_Muncul, Indikasi_Tidak_Aktif",
                "Rumus/Logika": "Skor mentah = max(normalisasi absen, normalisasi izin/cuti, 0,70 × normalisasi pulang awal, 0,80 × normalisasi bulan buruk, normalisasi bulan tidak muncul, indikasi tidak aktif). Metode max dipakai sebagai sinyal perhatian: jika salah satu indikator tinggi, karyawan masuk perhatian khusus. Setelah itu diterapkan transformasi skor^0,75.",
                "Makna": "Mengukur sinyal perhatian khusus terhadap pola presensi karyawan. Skor ini bukan penjumlahan penalti, tetapi penanda awal bahwa ada indikator presensi yang perlu diperhatikan."
            },
            {
                "Atribut": "Skor_Risiko_Presensi",
                "Sumber dari agregasi": "Global_Rata_Absen_Tanpa_Alasan_Pct, Global_Rata_Izin_Cuti_Pct, Global_Total_Pulang_Awal, Jumlah_Bulan_Tidak_Muncul",
                "Rumus/Logika": "Skor_Risiko_Presensi =\n3,00 × normalisasi alpa/tanpa alasan\n+ 1,50 × normalisasi izin/cuti\n+ 1,00 × normalisasi pulang awal\n+ 1,00 × normalisasi bulan tidak muncul\n\nSetelah skor mentah terbentuk, diterapkan transformasi skor^0,70.",
                "Makna": "Mengukur risiko presensi dari faktor langsung. Total absen, hadir rendah, bulan buruk, dan variasi tidak dijadikan penalti utama agar satu kejadian tidak dihitung berulang."
            },
        ]), ["Atribut", "Sumber dari agregasi", "Rumus/Logika", "Makna"], "Fitur klasterisasi yang dibentuk dari hasil agregasi", [2, 5, 6, 5])
        self._simple_table(fitur, [
            ("Agregasi", "Menghasilkan ringkasan presensi seperti rata-rata hadir, presensi tidak penuh, izin/cuti, alpa, variasi, pulang awal, bulan buruk, dan bulan tidak muncul."),
            ("Pembentukan fitur", "Mengubah ringkasan agregasi menjadi dua skor mentah: Skor_Atensi_Khusus dan Skor_Risiko_Presensi."),
            ("Transformasi penyeimbang", "Menerapkan pangkat 0,75 pada atensi dan 0,70 pada risiko. Angka ini bukan rumus baku, tetapi parameter penyesuaian yang dipakai agar skor ekstrem tidak terlalu mendominasi setelah masuk K-Means."),
            ("Normalisasi", "Menyamakan skala hasil transformasi ke rentang 0 sampai 1 sebelum dihitung jaraknya oleh K-Means."),
        ], ("Tahap", "Peran"))
        self._info_box(fitur, "Pangkat 0,75 dan 0,70 dipakai setelah skor mentah terbentuk, sebelum Min-Max. Nilai ini bukan berasal dari rumus baku K-Means, tetapi dari penyesuaian pada data agar skor yang sangat tinggi tidak langsung terlalu jauh dari data lain. Karena pangkatnya tetap bernilai positif dan di bawah 1, urutan data tidak berubah: karyawan dengan risiko lebih tinggi tetap berada lebih tinggi, hanya jaraknya dibuat lebih wajar. Risiko memakai 0,70 karena rumus risiko berbobot dan rentangnya lebih lebar, sedangkan atensi memakai 0,75 karena skor atensi sudah memakai metode maksimum sehingga sebarannya tidak selebar skor risiko.", "Catatan transformasi 0,75 dan 0,70")
        self._info_box(fitur, "Skor risiko tidak memakai semua kolom yang nilainya saling berkaitan. Pada rumus utama, setiap kondisi dihitung pada sumbernya masing-masing: alpa masuk ke faktor alpa/tanpa alasan, izin atau cuti masuk ke faktor izin/cuti, pulang awal masuk ke faktor pulang awal, dan bulan tidak muncul masuk ke faktor bulan tidak muncul. Kolom seperti total absen, hadir rendah, bulan buruk, dan variasi tetap disimpan untuk EDA serta analisis hasil cluster, tetapi tidak dijadikan penalti utama agar satu kejadian tidak terhitung berulang.", "Catatan perhitungan risiko")
        self._info_box(fitur, "Contoh: jika seorang karyawan alpa satu hari, kejadian itu dihitung pada faktor alpa/tanpa alasan. Nilai yang sama tidak dihitung lagi sebagai penalti tambahan melalui total absen, hadir rendah, bulan buruk, atau variasi. Dengan cara ini, skor risiko lebih mewakili sumber masalah presensi, bukan akumulasi dari indikator yang saling turunan.", "Cara membaca rumus")
        self._preview_table(fitur, self._feature_formation_preview(), "Hasil pembentukan fitur klasterisasi sebelum Min-Max")
        self._info_box(fitur, "Tabel di atas belum menunjukkan hasil cluster. Nilai tersebut masih berupa skor mentah dan skor setelah transformasi. Hasil transformasi akan dinormalisasi pada tahap berikutnya, lalu dipakai sebagai input K-Means.", "Batasan tahap pembentukan fitur")

    def process_aggregate(self):
        try:
            if fetch_table("cleaned_all", self.base_dir).empty: clean_database(self.base_dir)
            df = aggregate_database(self.base_dir)
            messagebox.showinfo("Selesai", f"Encoding, agregasi, dan pembentukan fitur selesai: {len(df)} karyawan.")
            self.show_step(3)
        except Exception as e: messagebox.showerror("Gagal", str(e))

    def render_step_4(self):
        self._button(self.action_bar, "Jalankan EDA", self.process_eda, PURPLE).pack(side="right")
        card = self._card(self.content, "Exploratory Data Analysis (EDA) Ringkas")
        stat = fetch_table("eda_statistik", self.base_dir)
        ringkas = fetch_table("eda_ringkasan_bulanan", self.base_dir)
        if stat.empty:
            tk.Label(card, text="EDA belum dibuat. Klik Jalankan EDA setelah tahap encoding, agregasi, dan pembentukan fitur selesai.", bg="white", fg=MUTED).pack(anchor="w", padx=14, pady=10)
            self._info_box(card, "EDA dipakai untuk membaca data sebelum normalisasi dan K-Means. Pada versi ringkas ini, EDA hanya menampilkan bagian yang paling kuat: distribusi encoding, tren agregat bulanan, dan sebaran fitur K-Means.", "Catatan EDA")
            return

        self._info_box(card, "EDA pada program ini berfungsi sebagai pemeriksaan awal sebelum normalisasi dan K-Means. Fokusnya bukan memperbanyak grafik, tetapi memastikan kode presensi, tren bulanan, dan fitur input K-Means sudah masuk akal untuk dianalisis.", "Makna tahap EDA")
        self._simple_table(card, [
            ("1. Encoding presensi", "Menunjukkan kategori presensi yang dominan setelah kode asli diubah menjadi kategori dan nilai numerik."),
            ("2. Agregat bulanan", "Menunjukkan tren hadir, absen, izin/cuti, dan jumlah karyawan aktif pada setiap bulan."),
            ("3. Fitur K-Means", "Menunjukkan sebaran Skor Atensi Khusus dan Skor Risiko Presensi sebelum dinormalisasi."),
        ], ("Bagian EDA", "Yang dibaca"))

        pipe = fetch_table("eda_ringkasan_pipeline", self.base_dir)
        if not pipe.empty:
            keep = pipe[pipe["Tabel_Sumber"].isin(["encoded_daily_all", "agregat_bulanan", "fitur_kmeans_raw"])].copy()
            keep_cols = [c for c in ["Tahap_Data", "Jumlah_Baris", "Makna"] if c in keep.columns]
            self._preview_table(card, keep[keep_cols], "Ringkasan data utama yang masuk EDA")

        enc = self._card(self.content, "A. EDA Encoding Presensi")
        self._info_box(enc, "Bagian ini cukup menampilkan distribusi kategori presensi. Tabel kode paling sering muncul tidak ditampilkan lagi agar halaman tidak terlalu penuh; detail kode tetap bisa dilihat pada tahap Encoding dan Agregasi.", "Fokus encoding")
        enc_cat = fetch_table("eda_encoding_kategori", self.base_dir)
        if not enc_cat.empty:
            self._preview_table(enc, enc_cat, "Distribusi kategori presensi setelah encoding")
        self._plot_eda_encoding_graph(enc)

        ag = self._card(self.content, "B. EDA Agregat Bulanan")
        self._info_box(ag, "Bagian ini menunjukkan pola awal presensi per bulan sebelum clustering. Fokusnya pada persentase hadir, absen, izin/cuti, dan jumlah karyawan yang terbaca setiap bulan.", "Fokus agregat bulanan")
        if not ringkas.empty:
            cols = [c for c in ["Bulan", "Jumlah_Karyawan", "Rata_Hadir_Aktivitas_Pct", "Rata_Absent_Pct", "Rata_Izin_Cuti_Pct", "Rata_Skor_Presensi"] if c in ringkas.columns]
            ag_view = ringkas[cols].copy()
            self._preview_table(ag, ag_view, "Ringkasan agregat bulanan yang dipakai untuk EDA")
        self._plot_eda_monthly_graphs(ag)

        ft = self._card(self.content, "C. EDA Fitur K-Means")
        self._info_box(ft, "Bagian ini membaca dua indikator komposit yang menjadi dasar clustering, yaitu Skor Atensi Khusus dan Skor Risiko Presensi. Tujuannya untuk melihat variasi fitur sebelum Min-Max Normalization.", "Fokus fitur")
        preview = self._feature_formation_preview()
        if not preview.empty:
            cols = [c for c in ["Nama", "NRP", "Skor_Atensi_Khusus_Mentah", "Skor_Risiko_Presensi_Mentah", "Atensi_Setelah_Transformasi", "Risiko_Setelah_Transformasi"] if c in preview.columns]
            self._preview_table(ft, preview[cols], "Sebaran fitur K-Means sebelum Min-Max")
        self._plot_eda_feature_graphs(ft)
        self._info_box(ft, "Kesimpulan EDA: data sudah dibaca dari sisi encoding, tren bulanan, dan fitur K-Means. Setelah tahap ini, fitur dinormalisasi agar skala atensi dan risiko seimbang saat dihitung menggunakan jarak Euclidean.", "Cara menjelaskan saat sidang")

    def _ordered_month_df(self, df):
        if df is None or df.empty or "Bulan" not in df.columns:
            return pd.DataFrame()
        month_order = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september", "oktober", "november", "desember"]
        order_map = {m: i for i, m in enumerate(month_order)}
        out = df.copy()
        out["_urut_bulan"] = out["Bulan"].astype(str).str.lower().map(order_map).fillna(99).astype(int)
        return out.sort_values(["_urut_bulan", "Bulan"]).drop(columns=["_urut_bulan"], errors="ignore").reset_index(drop=True)

    def _plot_eda_encoding_graph(self, parent):
        enc_cat = fetch_table("eda_encoding_kategori", self.base_dir)
        if enc_cat is None or enc_cat.empty or "Kategori_Presensi" not in enc_cat.columns:
            self._info_box(parent, "Grafik encoding belum dapat dibuat karena distribusi kategori presensi belum tersedia.", "Catatan grafik encoding")
            return
        plot_df = enc_cat.copy().sort_values("Jumlah_Baris", ascending=True).tail(10)
        fig = Figure(figsize=(9, 4.0), dpi=100)
        ax = fig.add_subplot(111)
        ax.barh(plot_df["Kategori_Presensi"].astype(str), pd.to_numeric(plot_df["Jumlah_Baris"], errors="coerce").fillna(0))
        ax.set_title("Grafik EDA: Distribusi Kategori Presensi Setelah Encoding")
        ax.set_xlabel("Jumlah baris harian")
        ax.set_ylabel("Kategori presensi")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        self._embed_fig(parent, fig)

    def _plot_eda_monthly_graphs(self, parent):
        ringkas = self._ordered_month_df(fetch_table("eda_ringkasan_bulanan", self.base_dir))
        if ringkas.empty:
            self._info_box(parent, "Grafik EDA agregat belum dapat dibuat karena tabel ringkasan bulanan belum tersedia. Jalankan tahap Encoding, Agregasi & Fitur, lalu jalankan EDA kembali.", "Catatan grafik agregat")
            return

        bulan = ringkas["Bulan"].astype(str).str.title().tolist()

        # Grafik 1: dipisahkan agar tren kehadiran tidak menutupi pola absen/izin-cuti.
        if "Rata_Hadir_Aktivitas_Pct" in ringkas.columns:
            vals_hadir = pd.to_numeric(ringkas["Rata_Hadir_Aktivitas_Pct"], errors="coerce").fillna(0.0) * 100
            fig1 = Figure(figsize=(9, 3.6), dpi=100)
            ax1 = fig1.add_subplot(111)
            ax1.plot(bulan, vals_hadir, marker="o", label="Rata-rata Hadir (%)")
            ax1.set_title("Grafik EDA 1: Tren Kehadiran Bulanan")
            ax1.set_xlabel("Bulan")
            ax1.set_ylabel("Persentase hadir (%)")
            ax1.set_ylim(0, 100)
            ax1.grid(alpha=0.25)
            ax1.legend(fontsize=9)
            ax1.tick_params(axis="x", rotation=25)
            fig1.tight_layout()
            self._embed_fig(parent, fig1)

        # Grafik 2: absen dan izin/cuti dibuat terpisah karena nilainya jauh lebih kecil dari hadir.
        low_cols = [
            ("Rata_Absent_Pct", "Rata-rata Absen (%)", "o"),
            ("Rata_Izin_Cuti_Pct", "Rata-rata Izin/Cuti (%)", "s"),
        ]
        available = []
        max_val = 0.0
        for col, label, marker in low_cols:
            if col in ringkas.columns:
                vals = pd.to_numeric(ringkas[col], errors="coerce").fillna(0.0) * 100
                available.append((vals, label, marker))
                try:
                    max_val = max(max_val, float(vals.max()))
                except Exception:
                    pass
        if available:
            fig2 = Figure(figsize=(9, 3.6), dpi=100)
            ax2 = fig2.add_subplot(111)
            for vals, label, marker in available:
                ax2.plot(bulan, vals, marker=marker, label=label)
            ax2.set_title("Grafik EDA 2: Tren Ketidakhadiran dan Izin/Cuti Bulanan")
            ax2.set_xlabel("Bulan")
            ax2.set_ylabel("Persentase (%)")
            ax2.set_ylim(0, max(20, min(100, max_val + 5)))
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=9)
            ax2.tick_params(axis="x", rotation=25)
            fig2.tight_layout()
            self._embed_fig(parent, fig2)
            self._info_box(parent, "Grafik kehadiran dan ketidakhadiran dipisahkan karena nilai hadir berada pada rentang tinggi, sedangkan absen dan izin/cuti berada pada rentang lebih rendah. Pemisahan ini membuat pola absen dan izin/cuti lebih mudah dibaca.", "Catatan pembacaan grafik EDA")

    def _plot_eda_feature_graphs(self, parent):
        fitur = fetch_table("fitur_kmeans_raw", self.base_dir)
        if fitur is None or fitur.empty:
            fitur = fetch_table("agregat_all", self.base_dir)
        if fitur is None or fitur.empty:
            self._info_box(parent, "Grafik fitur belum dapat dibuat karena fitur K-Means belum tersedia.", "Catatan grafik fitur")
            return

        x_col = "Skor_Atensi_Transform" if "Skor_Atensi_Transform" in fitur.columns else "Skor_Atensi_Khusus"
        y_col = "Skor_Risiko_Transform" if "Skor_Risiko_Transform" in fitur.columns else "Skor_Risiko_Presensi"
        if x_col in fitur.columns and y_col in fitur.columns:
            x = pd.to_numeric(fitur[x_col], errors="coerce")
            y = pd.to_numeric(fitur[y_col], errors="coerce")
            mask = x.notna() & y.notna()
            if mask.any():
                fig1 = Figure(figsize=(8.5, 4.2), dpi=100)
                ax1 = fig1.add_subplot(111)
                ax1.scatter(x[mask], y[mask])
                if "Name" in fitur.columns and mask.sum() <= 20:
                    for _, row in fitur.loc[mask].iterrows():
                        ax1.annotate(str(row.get("Name", ""))[:14], (float(row[x_col]), float(row[y_col])), fontsize=7, alpha=0.75)
                ax1.set_title("Grafik EDA: Sebaran Fitur Atensi dan Risiko Sebelum Min-Max")
                ax1.set_xlabel(x_col)
                ax1.set_ylabel(y_col)
                ax1.grid(alpha=0.25)
                fig1.tight_layout()
                self._embed_fig(parent, fig1)

    def process_eda(self):
        try:
            if fetch_table("cleaned_all", self.base_dir).empty: clean_database(self.base_dir)
            if fetch_table("agregat_all", self.base_dir).empty: aggregate_database(self.base_dir)
            build_eda_statistics(self.base_dir)
            messagebox.showinfo("Selesai", "EDA ringkas selesai dibuat.")
            self.show_step(4)
        except Exception as e: messagebox.showerror("Gagal", str(e))

    def render_step_5(self):
        self._button(self.action_bar, "Jalankan Normalisasi", self.process_normalize, GREEN).pack(side="right")
        card = self._card(self.content, "Normalisasi")
        tk.Label(card, text="Tahap normalisasi berfokus pada dua atribut klasterisasi yang sudah dibentuk dan ditransformasikan pada tahap Encoding, Agregasi & Fitur. Pada tahap ini program menyamakan skala atribut transformasi tersebut ke rentang 0 sampai 1 agar perhitungan jarak Euclidean tidak didominasi oleh atribut yang rentangnya lebih besar.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=6)
        self._info_box(card, "Alur normalisasi: skor mentah dari hasil agregasi -> transformasi penyeimbang -> Min-Max -> atribut final untuk clustering. Jadi yang dinormalisasi bukan seluruh kolom agregasi, melainkan dua atribut hasil transformasi yang dibentuk dari hasil agregasi.", "Posisi normalisasi dalam alur")
        self._info_box(card, "Rumus Min-Max Normalization: x' = (x - min(x)) / (max(x) - min(x)). Jika nilai maksimum dan minimum sama, hasil normalisasi dibuat 0 agar tidak terjadi pembagian dengan nol. Pada tahap ini yang dibahas adalah perubahan skala nilai. Pembentukan dan alasan pemilihan atribut sudah ditunjukkan pada tahap Encoding, Agregasi & Fitur dan diringkas kembali pada tahap Clustering Final.", "Rumus normalisasi")
        self._info_box(card, "Visualisasi normalisasi tidak ditampilkan karena hasil normalisasi memang berada pada rentang 0 sampai 1. Pembanding yang digunakan adalah tabel sebelum dan sesudah normalisasi.", "Cara membaca normalisasi")
        self._preview_table(card, self._normalization_before_view(), "Sebelum Min-Max: atribut klasterisasi dari tahap pembentukan fitur")
        self._preview_table(card, self._normalization_after_view(), "Sesudah Min-Max: atribut final yang masuk K-Means")
        self._info_box(card, "Atensi adalah indeks perhatian khusus yang dibentuk dari indikator agregasi. Risiko Presensi adalah skor gabungan mentah berbobot. Sebelum Min-Max, kedua skor diberi transformasi penyeimbang. Pangkat 0,75 dan 0,70 dipakai untuk melembutkan nilai ekstrem tanpa membuang data dan tanpa mengubah urutan skor. Setelah itu, hasilnya baru dinormalisasi ke rentang 0 sampai 1.", "Catatan atribut normalisasi")
        comp = self._normalization_compare_table()
        if not comp.empty:
            self._preview_table(card, comp, "Ringkasan perbandingan sebelum dan sesudah Min-Max")

    def process_normalize(self):
        try:
            if fetch_table("agregat_all", self.base_dir).empty: aggregate_database(self.base_dir)
            self.df_norm = normalize_database(self.base_dir)
            messagebox.showinfo("Selesai", f"Normalisasi selesai: {len(self.df_norm)} karyawan.")
            self.show_step(5)
        except Exception as e: messagebox.showerror("Gagal", str(e))

    def _get_kmeans_input_df(self):
        """Mengambil dataset final untuk K-Means dari hasil normalisasi.

        Tabel agregasi tetap dipakai untuk identitas dan interpretasi, sedangkan
        atribut yang masuk K-Means diambil dari normalized_all agar tahap
        Normalisasi benar-benar menjadi sumber input clustering.
        """
        aggr = fetch_table("agregat_all", self.base_dir)
        if aggr.empty:
            aggr = aggregate_database(self.base_dir)
        norm = fetch_table("normalized_all", self.base_dir)
        if norm.empty:
            norm = normalize_database(self.base_dir)
        if aggr.empty:
            return pd.DataFrame()
        if norm.empty:
            return aggr

        final_cols = [c for c in ["Name", "NRP", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"] if c in norm.columns]
        norm_use = norm[final_cols].copy()
        drop_cols = [c for c in ["Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"] if c in aggr.columns]
        base = aggr.drop(columns=drop_cols, errors="ignore").copy()

        keys = [c for c in ["Name", "NRP"] if c in base.columns and c in norm_use.columns]
        if keys:
            return base.merge(norm_use, on=keys, how="left")
        out = base.reset_index(drop=True)
        for c in ["Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"]:
            if c in norm_use.columns:
                out[c] = norm_use[c].reset_index(drop=True)
        return out

    def render_step_6(self):
        panel = tk.Frame(self.action_bar, bg="white"); panel.pack(side="right")
        tk.Label(panel, text="Rentang WCSS: K=1 sampai 8", bg="white", fg=TEXT, font=("Trebuchet MS", 9, "bold")).pack(side="left", padx=(0, 8))
        self._button(panel, "Jalankan Penentuan K", self.process_kmeans, PURPLE).pack(side="left")
        card = self._card(self.content, "Penentuan K dengan Elbow dan Silhouette")
        self._info_box(card, "Tahap ini dipakai untuk melihat calon jumlah cluster. Program menghitung WCSS dari K=1 sampai K=8, lalu mengambil beberapa kandidat K dari sekitar titik Elbow. Setiap kandidat dibandingkan dengan Silhouette dan distribusi anggota. Distribusi tidak harus sama rata, karena pada data presensi perusahaan biasanya kelompok karyawan stabil memang lebih banyak daripada kelompok yang perlu perhatian.", "Alur penentuan K")
        self._simple_table(card, [
            ("Elbow/WCSS", "WCSS = ΣΣ ||xᵢ - cⱼ||²", "Mencari titik siku dari penurunan WCSS sebagai kandidat jumlah cluster."),
            ("Silhouette", "s(i) = (b(i) - a(i)) / max(a(i), b(i))", "Menilai kualitas pemisahan cluster untuk setiap K kandidat. Nilai yang lebih besar menunjukkan pemisahan yang lebih baik."),
            ("Distribusi/Kepadatan", "rasio = anggota terkecil / anggota terbesar", "Membantu membaca bentuk pembagian anggota. Rasio kecil tidak selalu salah, terutama jika secara konteks memang ada kelompok mayoritas dan minoritas."),
            ("Rentang K", "WCSS diuji pada K=1 sampai K=8", "K=1 hanya dipakai untuk WCSS. Silhouette dihitung pada K kandidat minimal K=2 karena membutuhkan paling sedikit dua cluster."),
            ("Keputusan K", "Elbow + Silhouette + konteks distribusi", "K final mengikuti kandidat dengan pemisahan terbaik, lalu distribusi anggota dibaca untuk memastikan hasilnya masih masuk akal secara konteks presensi."),
        ], ("Bagian", "Rumus", "Fungsi"))
        metrics = self._load_metrics(fetch_table("evaluasi_kmeans", self.base_dir))
        if not metrics:
            tk.Label(card, text="Belum ada hasil penentuan K. Klik Jalankan Penentuan K setelah tahap normalisasi selesai.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=800, justify="left").pack(anchor="w", padx=14, pady=10)
            return
        wcss_table = metrics.get("wcss_table") or []
        if wcss_table:
            self._preview_table(card, pd.DataFrame(wcss_table), "Tabel WCSS untuk grafik Elbow")
        kandidat = metrics.get("candidate_table") or []
        if kandidat:
            self._preview_table(card, self._candidate_selection_view(pd.DataFrame(kandidat)), "Tabel uji Silhouette pada K kandidat dari Elbow")
        rows = []
        for key, label in [("elbow_k", "K saran Elbow"), ("silhouette_candidate_ks", "K kandidat yang diuji Silhouette"), ("best_silhouette_k", "K dengan nilai Silhouette maksimum"), ("best_distribution_k", "K dengan distribusi paling rata (pembanding)"), ("best_healthy_k", "K kandidat dengan anggota cukup"), ("best_k", "K acuan untuk clustering final"), ("silhouette", "Silhouette pada K acuan")]:
            if key in metrics and metrics.get(key) is not None:
                val = metrics.get(key)
                val = self._format_metric_value(key, val)
                rows.append((label, str(val)))
        rows.append(("Distribusi anggota pada K terpilih", str(metrics.get("cluster_counts", "-"))))
        if metrics.get("selection_note"):
            rows.append(("Dasar pemilihan K", str(metrics.get("selection_note"))))
        self._simple_table(card, rows, ("Indikator", "Nilai"))
        self._plot_validation(card, metrics, None, show_elbow=True, show_silhouette=False)
        self._plot_candidate_silhouette_plots(card, metrics)
        self._info_box(card, "Setelah kandidat K dibandingkan, buka tahap Clustering Final & Evaluasi. Di tahap tersebut tersedia pilihan K final untuk menjalankan clustering dan menampilkan anggota cluster, scatter plot, silhouette final, serta metrik evaluasi.", "Langkah berikutnya")

    def process_kmeans(self):
        try:
            df = self._get_kmeans_input_df()
            if df.empty:
                raise ValueError("Dataset K-Means kosong. Jalankan tahap agregasi dan normalisasi terlebih dahulu.")
            out, metrics = run_kmeans_auto(df, 1, 8, min_cluster_size=2)
            metrics_sql = {}
            for k, v in (metrics or {}).items():
                if isinstance(v, (dict, list, tuple)):
                    metrics_sql[k] = json.dumps(v, ensure_ascii=False)
                else:
                    metrics_sql[k] = v
            with __import__('sqlite3').connect(db_path(self.base_dir)) as conn:
                # Tahap ini hanya menyimpan hasil penentuan K, bukan anggota cluster final.
                # Anggota cluster dibuat pada tahap Clustering Final & Evaluasi setelah K final dipilih.
                pd.DataFrame([metrics_sql]).to_sql("evaluasi_kmeans", conn, if_exists="replace", index=False)
                try:
                    conn.execute("DROP TABLE IF EXISTS hasil_klaster")
                except Exception:
                    pass
            self.df_cluster = pd.DataFrame()
            messagebox.showinfo("Selesai", "Penentuan K selesai. Lihat tabel kandidat untuk membandingkan Elbow, Silhouette, dan distribusi anggota cluster.")
            self.show_step(6)
        except Exception as e:
            messagebox.showerror("Gagal", f"Proses penentuan K gagal dijalankan:\n{e}")

    def render_step_7(self):
        eval_df = fetch_table("evaluasi_kmeans", self.base_dir)
        metrics = self._load_metrics(eval_df)
        suggested_k = metrics.get("best_k", 2) if metrics else 2

        panel = tk.Frame(self.action_bar, bg="white"); panel.pack(side="right")
        tk.Label(panel, text="K final", bg="white", fg=TEXT, font=("Trebuchet MS", 9, "bold")).pack(side="left", padx=(0, 4))
        self.final_k_var = tk.StringVar(value=str(int(suggested_k) if suggested_k else 2))
        tk.Entry(panel, textvariable=self.final_k_var, width=4, font=("Trebuchet MS", 9)).pack(side="left", padx=(0, 8))
        self._button(panel, "Jalankan Clustering Final", self.process_final_clustering, PURPLE).pack(side="left")

        card = self._card(self.content, "Clustering Final dan Evaluasi")
        self._info_box(card, "Tahap ini dijalankan setelah tahap Elbow dan Silhouette selesai. Nilai K final dipilih berdasarkan hasil penentuan K sebelumnya. K-Means kemudian bekerja secara berurutan: menentukan centroid awal, menghitung jarak Euclidean setiap karyawan ke centroid, menempatkan karyawan pada centroid terdekat, memperbarui centroid dari rata-rata anggota cluster, lalu mengulang proses sampai stabil. Tahap Perbandingan Otomatis & Manual hanya mengecek ulang hasil akhir tersebut, bukan memindahkan proses K-Means ke bagian akhir.", "Makna tahap clustering final")
        self._simple_table(card, [
            ("1. Input", "Mengambil atribut K-Means hasil transformasi dan Min-Max: Skor Atensi Khusus dan Skor Risiko Presensi."),
            ("2. K final", "Menggunakan jumlah cluster yang dipilih dari tahap Elbow dan Silhouette."),
            ("3. Centroid awal", "Program menentukan pusat cluster awal sebagai titik pembanding pertama."),
            ("4. Euclidean Distance", "Setiap data karyawan dihitung jaraknya ke seluruh centroid."),
            ("5. Penentuan cluster", "Data masuk ke cluster dengan jarak centroid paling dekat."),
            ("6. Pembaruan centroid", "Centroid dihitung ulang dari rata-rata anggota cluster, lalu proses diulang sampai stabil."),
            ("7. Output dan evaluasi", "Program menampilkan label cluster, centroid akhir, scatter plot, interpretasi, dan metrik evaluasi final."),
        ], ("Urutan", "Keterangan"))
        attr_df = pd.DataFrame([
            {
                "Atribut": "Skor_Atensi_Khusus",
                "Asal Data Agregasi": "Global_Rata_Absen, Global_Rata_Izin_Cuti_Pct, Global_Total_Pulang_Awal, Jumlah_Bulan_Buruk, Jumlah_Bulan_Tidak_Muncul, Indikasi_Tidak_Aktif",
                "Rumus/Logika": "Skor mentah = max(normalisasi absen, normalisasi izin/cuti, 0,70 × normalisasi pulang awal, 0,80 × normalisasi bulan buruk, normalisasi bulan tidak muncul, indikasi tidak aktif). Transformasi = skor mentah^0,75, lalu Min-Max.",
                "Alasan Pemilihan": "Mewakili kondisi yang perlu perhatian khusus. Bentuk maksimum dipakai agar satu masalah presensi yang kuat tetap terbaca sebagai atensi tinggi. Pangkat 0,75 dipakai sebagai penyesuaian ringan pada skor atensi. Karena skor atensi sudah memakai metode maksimum, nilainya hanya perlu dilembutkan agar data ekstrem tidak terlalu mendominasi jarak K-Means.",
                "Fungsi": "Sumbu X scatter dan input K-Means"
            },
            {
                "Atribut": "Skor_Risiko_Presensi_Normalized",
                "Asal Data Agregasi": "Global_Rata_Absen_Tanpa_Alasan_Pct, Global_Rata_Izin_Cuti_Pct, Global_Total_Pulang_Awal, Jumlah_Bulan_Tidak_Muncul",
                "Rumus/Logika": "Skor mentah = 3,00×normalisasi alpa/tanpa alasan + 1,50×normalisasi izin/cuti + 1,00×normalisasi pulang awal + 1,00×normalisasi bulan tidak muncul. Transformasi = skor mentah^0,70, lalu Min-Max.",
                "Alasan Pemilihan": "Mewakili risiko presensi dari faktor mentah yang lebih langsung. Formula ini menghindari penalti berlapis. Pangkat 0,70 dipakai karena skor risiko berbobot memiliki rentang yang lebih lebar, sehingga nilai ekstrem perlu dilembutkan sebelum Min-Max.",
                "Fungsi": "Sumbu Y scatter dan input K-Means"
            },
        ])
        self._responsive_table(card, attr_df, ["Atribut", "Asal Data Agregasi", "Rumus/Logika", "Alasan Pemilihan", "Fungsi"], "Atribut yang digunakan untuk klasterisasi", [2, 4, 5, 5, 3])
        self._info_box(card, "Skor risiko menggunakan komponen yang tidak saling menumpuk. Contohnya, alpa sudah dihitung pada komponen alpa/tanpa alasan, sehingga tidak dihukum ulang melalui total absen, hadir rendah, bulan buruk, dan variasi pada rumus utama.", "Catatan anti penalti ganda")
        self._simple_table(card, [
            ("Euclidean Distance", "d(x,c)=sqrt(Σ(xi-ci)^2)", "Mengukur jarak setiap data karyawan terhadap centroid cluster."),
            ("Centroid", "Cj=(1/nj)Σxi", "Menentukan titik pusat cluster dari rata-rata anggota cluster."),
        ], ("Konsep", "Rumus", "Fungsi dalam K-Means"))

        if metrics:
            self._simple_table(card, [
                ("K saran dari tahap Elbow & Silhouette", str(metrics.get("best_k", "-"))),
                ("K kandidat yang diuji", str(metrics.get("silhouette_candidate_ks", "-"))),
                ("Tindakan", "Masukkan K final pada bagian kanan atas, lalu klik Jalankan Clustering Final."),
            ], ("Bagian", "Nilai"))
        else:
            tk.Label(card, text="Belum ada hasil penentuan K. Jalankan tahap Elbow & Silhouette terlebih dahulu.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=10)
            return

        dfc = fetch_table("hasil_klaster", self.base_dir)
        if dfc.empty:
            tk.Label(card, text="Belum ada hasil clustering final. Pilih K final di kanan atas, lalu klik Jalankan Clustering Final.", bg="white", fg=MUTED, font=("Trebuchet MS", 10), wraplength=820, justify="left").pack(anchor="w", padx=14, pady=10)
            return

        eval_df = fetch_table("evaluasi_kmeans", self.base_dir)
        metrics = self._load_metrics(eval_df)
        if metrics:
            rows = []
            for key, label in [("best_k", "K final"), ("elbow_k", "K saran Elbow"), ("best_silhouette_k", "K dengan nilai Silhouette maksimum pada kandidat"), ("silhouette", "Silhouette Score final"), ("silhouette_kualitas", "Kategori Silhouette"), ("calinski_harabasz", "Calinski-Harabasz Index"), ("davies_bouldin", "Davies-Bouldin Index"), ("inertia", "Inertia/WCSS final")]:
                if key in metrics and metrics.get(key) is not None:
                    val = metrics.get(key)
                    if isinstance(val, float): val = round(val, 4)
                    rows.append((label, str(val)))
            rows.append(("Jumlah anggota per cluster", str(metrics.get("cluster_counts", "-"))))
            if metrics.get("warnings"):
                rows.append(("Catatan evaluasi", "; ".join(map(str, metrics.get("warnings") or []))))
            self._simple_table(card, rows, ("Indikator", "Nilai"))
            sil_sum = metrics.get("silhouette_cluster_summary") or []
            if sil_sum:
                self._preview_table(card, pd.DataFrame(sil_sum), "Ringkasan silhouette per cluster")
            sil_detail = metrics.get("silhouette_detail") or []
            if sil_detail:
                self._preview_table(card, pd.DataFrame(sil_detail), "Detail silhouette per karyawan")
        calc_for_centroid = self._build_kmeans_manual_distance_table()
        if not calc_for_centroid.get("empty"):
            self._responsive_table(card, calc_for_centroid.get("centroids"),
                calc_for_centroid.get("centroid_cols", []),
                "Centroid akhir hasil clustering", [1] + [2] * max(1, len(calc_for_centroid.get("centroid_cols", [])) - 1))
            self._info_box(card,
                "Centroid akhir ini adalah titik pusat cluster yang dipakai pada visualisasi scatter. Tanda silang pada scatter menunjukkan posisi centroid berdasarkan atribut K-Means yang sudah dinormalisasi.",
                "Cara membaca centroid akhir")
        self._preview_table(card, self._compact_presence_view(dfc, include_cluster=True), "Hasil cluster final per karyawan")
        summary = self.cluster_summary(dfc)
        self._preview_table(card, summary, "Ringkasan interpretasi cluster")
        tk.Label(card, text="Kesimpulan Hasil Cluster", bg="white", fg=TEXT, font=("Trebuchet MS", 12, "bold")).pack(anchor="w", padx=14, pady=(10,2))
        tk.Label(card, text=self.make_insight(summary), bg="white", fg=MUTED, wraplength=800, justify="left", font=("Trebuchet MS", 10)).pack(anchor="w", padx=14, pady=(0,14))
        self._plot_cluster(card, dfc)
        self._info_box(card, "Scatter plot memakai atribut K-Means yang sama dengan proses clustering, yaitu Skor_Atensi_Khusus pada sumbu X dan Skor_Risiko_Presensi_Normalized pada sumbu Y. Posisi titik data tidak digeser; yang diberi sedikit jarak hanya label nomor titik agar tidak menumpuk. Tanda silang menunjukkan centroid akhir tiap cluster.", "Cara membaca scatter plot")
        self._plot_validation(card, metrics, dfc, show_elbow=False, show_silhouette=True)
        self._info_box(card, "Silhouette plot final digunakan setelah clustering terbentuk. Garis putus-putus menunjukkan rata-rata silhouette seluruh data, sedangkan garis titik-titik kecil di dalam blok menunjukkan rata-rata cluster masing-masing. Nilai mendekati 1 berarti pemisahan data makin jelas. Distribusi anggota tetap dibaca sebagai konteks, tetapi cluster tidak harus sama banyak.", "Cara membaca silhouette final")

    def process_final_clustering(self):
        try:
            df = self._get_kmeans_input_df()
            if df.empty:
                raise ValueError("Dataset K-Means kosong. Jalankan tahap agregasi dan normalisasi terlebih dahulu.")
            k = int(str(getattr(self, "final_k_var", tk.StringVar(value="2")).get()).strip())
            if k < 2:
                raise ValueError("K final untuk evaluasi silhouette minimal 2.")
            if k >= len(df):
                raise ValueError("K final harus lebih kecil dari jumlah data karyawan.")

            prev_metrics = self._load_metrics(fetch_table("evaluasi_kmeans", self.base_dir))
            out, metrics = run_kmeans_manual(df, k)
            for keep in ["elbow_k", "silhouette_candidate_ks", "best_silhouette_k", "best_healthy_k", "silhouette_per_k", "inertia_per_k", "cluster_counts_per_k", "wcss_table", "candidate_table"]:
                if keep in prev_metrics:
                    metrics[keep] = prev_metrics[keep]
            metrics["final_k_dipilih_pengguna"] = int(k)
            metrics["selection_note"] = f"Clustering final dijalankan dengan K={k} setelah tahap Elbow dan Silhouette digunakan untuk menentukan kandidat K."

            metrics_sql = {}
            for kk, vv in (metrics or {}).items():
                if isinstance(vv, (dict, list, tuple)):
                    metrics_sql[kk] = json.dumps(vv, ensure_ascii=False)
                else:
                    metrics_sql[kk] = vv
            with __import__('sqlite3').connect(db_path(self.base_dir)) as conn:
                out.to_sql("hasil_klaster", conn, if_exists="replace", index=False)
                pd.DataFrame([metrics_sql]).to_sql("evaluasi_kmeans", conn, if_exists="replace", index=False)
            self.df_cluster = out
            messagebox.showinfo("Selesai", f"Clustering final selesai dengan K={k}.")
            self.show_step(7)
        except Exception as e:
            messagebox.showerror("Gagal", f"Clustering final gagal dijalankan:\n{e}")

    def _load_metrics(self, eval_df):
        if eval_df is None or eval_df.empty:
            return {}
        row = eval_df.iloc[0].to_dict()
        out = {}
        for k, v in row.items():
            if isinstance(v, str):
                try:
                    out[k] = json.loads(v)
                    continue
                except Exception:
                    pass
            out[k] = v
        return out

    def _plot_validation(self, parent, metrics, dfc=None, show_elbow=True, show_silhouette=True):
        if not metrics:
            return
        inertia = metrics.get("inertia_per_k") or {}
        try:
            inertia = {int(k): float(v) for k, v in inertia.items()}
        except Exception:
            inertia = {}
        if show_elbow and inertia:
            fig = Figure(figsize=(9, 3.6), dpi=100); ax = fig.add_subplot(111)
            ks = sorted(inertia)
            ax.plot(ks, [inertia[k] for k in ks], marker="o")
            ax.set_title("Elbow Method - Inertia/WCSS per K")
            ax.set_xlabel("Jumlah Cluster (K)"); ax.set_ylabel("Inertia/WCSS")
            ax.grid(alpha=.25)
            elbow = metrics.get("elbow_k")
            if elbow is not None and int(elbow) in inertia:
                ax.axvline(int(elbow), linestyle="--", alpha=.8)
                ax.text(int(elbow), inertia[int(elbow)], f"  Elbow K={int(elbow)}", va="bottom")
            self._embed_fig(parent, fig)
            self._info_box(parent, "Cara membaca grafik Elbow: sumbu bawah adalah jumlah cluster (K), sumbu kiri adalah WCSS atau total jarak data ke pusat cluster. Saat K ditambah, nilai WCSS biasanya turun. Yang dicari adalah titik siku, yaitu titik ketika penurunan mulai melambat. Artinya, menambah cluster setelah titik itu tidak terlalu banyak memperbaiki hasil. Elbow dipakai sebagai saran awal jumlah cluster, bukan satu-satunya keputusan.", "Penjelasan grafik Elbow")

        if show_silhouette and dfc is not None and not dfc.empty and "Cluster" in dfc.columns:
            try:
                X = _prepare_numeric(dfc)
                labels = dfc["Cluster"].astype(int).to_numpy()
                fig = Figure(figsize=(9, 4.2), dpi=100); ax = fig.add_subplot(111)
                plot_silhouette_cluster_bars(X, labels, ax, title_prefix="Silhouette Plot K yang Dipakai")
                self._embed_fig(parent, fig)
                self._info_box(parent, "Cara membaca grafik Silhouette: setiap blok adalah satu cluster. Tinggi blok menunjukkan jumlah anggota cluster, sedangkan panjang area ke kanan menunjukkan nilai silhouette anggota cluster. Garis putus-putus adalah rata-rata keseluruhan data. Jika nilai mendekati 1, pemisahan cluster makin jelas. Distribusi anggota dibaca sebagai konteks, bukan syarat bahwa semua cluster harus berjumlah sama.", "Penjelasan grafik Silhouette")
            except Exception as e:
                self._info_box(parent, f"Grafik silhouette tidak bisa dibuat: {e}", "Catatan")
    def _simple_table(self, parent, rows, cols):
        """Tabel ringkas berbasis label dengan wrap otomatis.
        Dipakai untuk tabel konsep/rumus agar teks panjang tidak terpotong.
        """
        rows = list(rows or [])
        cols = tuple(cols or [])
        if not cols:
            return
        # Bobot kolom dibuat adaptif. Kolom penjelasan/fungsi/keterangan dibuat paling lebar.
        weights = []
        for c in cols:
            lc = str(c).lower()
            if any(tok in lc for tok in ["penerapan", "fungsi", "keterangan", "penjelasan", "nilai"]):
                weights.append(4)
            elif any(tok in lc for tok in ["rumus", "kode", "makna"]):
                weights.append(3)
            elif any(tok in lc for tok in ["status", "no"]):
                weights.append(1)
            else:
                weights.append(2)
        if len(cols) == 2:
            weights = [2, 6]
        elif len(cols) == 3:
            weights = [2, 3, 6]
        elif len(cols) == 4:
            weights = [2, 4, 5, 3]

        frame = tk.Frame(parent, bg="white", highlightthickness=1, highlightbackground="#cbd5e1")
        frame.pack(fill="x", expand=False, padx=14, pady=8)
        for i, w in enumerate(weights):
            frame.grid_columnconfigure(i, weight=max(1, int(w)))

        for i, c in enumerate(cols):
            tk.Label(frame, text=str(c), bg="#f8fafc", fg=TEXT,
                     font=("Trebuchet MS", 9, "bold"), padx=8, pady=7,
                     anchor="w", justify="left", wraplength=max(90, weights[i] * 90)).grid(row=0, column=i, sticky="nsew")

        for r_idx, row in enumerate(rows, start=1):
            bg = "#ffffff" if r_idx % 2 else "#f8fafc"
            values = list(row)
            if len(values) < len(cols):
                values.extend([""] * (len(cols) - len(values)))
            for c_idx, value in enumerate(values[:len(cols)]):
                w = weights[c_idx] if c_idx < len(weights) else 1
                msg = tk.Message(frame, text=str(value), bg=bg, fg=TEXT,
                                 font=("Trebuchet MS", 9), width=max(80, w * 95),
                                 justify="left")
                msg.grid(row=r_idx, column=c_idx, sticky="nsew", padx=8, pady=6)
                def _resize(event, widget=msg):
                    widget.configure(width=max(70, event.width - 16))
                msg.bind("<Configure>", _resize)

    def _info_box(self, parent, text, title="Cara membaca"):
        box = tk.Frame(parent, bg="#ecfeff", highlightthickness=1, highlightbackground="#67e8f9")
        box.pack(fill="x", padx=18, pady=10)
        tk.Label(box, text=title, bg="#ecfeff", fg="#0e7490", font=("Trebuchet MS", 11, "bold")).pack(anchor="w", padx=14, pady=(10, 3))
        msg = tk.Message(box, text=text, bg="#ecfeff", fg="#334155", font=("Trebuchet MS", 10), width=900, justify="left")
        msg.pack(anchor="w", fill="x", expand=True, padx=14, pady=(0, 10))
        def _resize(event, widget=msg):
            widget.configure(width=max(420, event.width - 32))
        box.bind("<Configure>", _resize)


    def _month_mean_cols(self, df, token):
        cols = [c for c in df.columns if token in str(c)]
        if not cols:
            return pd.Series([0.0] * len(df), index=df.index)
        return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)

    def _compact_presence_view(self, df, include_cluster=False):
        if df is None or df.empty:
            return df
        out = pd.DataFrame()
        for c in ["Cluster", "Name", "NRP", "Departemen", "Level"]:
            if c in df.columns and (include_cluster or c != "Cluster"):
                out[c] = df[c]
        if "Global_Rata_Hadir" in df.columns:
            # Kolom global adalah hasil mapping + fitur data asli terbaru.
            # Alias Rata_* tetap dibuat agar bagian ringkasan cluster, scatter,
            # dan interpretasi tidak mencari nama kolom lama yang sudah diganti.
            alias_map = {
                "Global_Rata_Hadir": "Rata_Hadir",
                "Global_Rata_Absen": "Rata_Absent",
                "Global_Rata_Absen_Tanpa_Alasan_Pct": "Rata_Absen_Tanpa_Alasan_Pct",
                "Global_Skor_Presensi": "Skor_Presensi",
            }
            detail_cols = [
                "Skor_Atensi_Khusus", "Skor_Risiko_Presensi", "Skor_Risiko_Presensi_Normalized",
                "Global_Rata_Hadir", "Global_Rata_Absen", "Global_Total_Absen_Tanpa_Alasan",
                "Global_Rata_Absen_Tanpa_Alasan_Pct", "Global_Total_Izin_Cuti", "Global_Rata_Izin_Cuti_Pct", "Global_Skor_Presensi",
                "Global_Std_Hadir", "Global_Std_Absen", "Jumlah_Bulan_Buruk",
                "Jumlah_Bulan_Aktif", "Jumlah_Bulan_Tidak_Muncul"
            ]
            for c in detail_cols:
                if c in df.columns:
                    out[c] = pd.to_numeric(df[c], errors="coerce").round(3)
            for src, dst in alias_map.items():
                if src in df.columns:
                    out[dst] = pd.to_numeric(df[src], errors="coerce").round(3)
            for needed in ["Rata_Hadir", "Rata_Absent", "Rata_Absen_Tanpa_Alasan_Pct", "Skor_Presensi"]:
                if needed not in out.columns:
                    out[needed] = 0.0
        else:
            out["Rata_Hadir"] = self._month_mean_cols(df, "Total_Hadir").round(3)
            out["Rata_Absent"] = self._month_mean_cols(df, "Total_Absent").round(3)
            out["Rata_Absen_Tanpa_Alasan_Pct"] = self._month_mean_cols(df, "Absent_Pct").round(3)
            out["Rata_Hadir_Aktivitas_Pct"] = self._month_mean_cols(df, "Hadir_Aktivitas_Pct").round(3)
            out["Skor_Presensi"] = self._month_mean_cols(df, "Avg_Nilai").round(3)
        return out


    def _cleaning_raw_preview(self):
        raw = fetch_table("raw_daily_all", self.base_dir)
        if raw is None or raw.empty:
            raw = fetch_table("raw_all", self.base_dir)
        if raw is None or raw.empty:
            return pd.DataFrame()
        cols = [c for c in ["Bulan", "Tanggal", "NRP", "Name", "Departemen", "Level", "Kode_Asli", "Status_Cleaning", "Is_Valid_Employee"] if c in raw.columns]
        view = raw[cols].copy()
        valid = view[view.get("Status_Cleaning", "").eq("Valid")].head(8) if "Status_Cleaning" in view.columns else view.head(8)
        invalid = view[~view.get("Status_Cleaning", "").eq("Valid")].head(8) if "Status_Cleaning" in view.columns else pd.DataFrame()
        out = pd.concat([valid, invalid], ignore_index=True)
        return out if not out.empty else view.head(16)


    def _candidate_k_list_for_plots(self, metrics, X):
        """Mengambil tiga kandidat K yang sudah ditentukan dari hasil Elbow.
        Untuk kasus elbow K=2, kandidat yang ditampilkan adalah K=2, K=3, dan K=4.
        """
        sil = metrics.get("silhouette_per_k") or {}
        available = sorted(int(k) for k, v in sil.items() if v is not None and int(k) >= 2 and int(k) < len(X))
        candidate_ks = metrics.get("silhouette_candidate_ks") or []
        try:
            chosen = [int(k) for k in candidate_ks if int(k) in available]
        except Exception:
            chosen = []
        if chosen:
            return sorted(chosen[:3])
        elbow = metrics.get("elbow_k")
        if elbow is not None and int(elbow) <= 2:
            preferred = [2, 3, 4]
        elif elbow is not None:
            e = int(elbow); preferred = [e - 1, e, e + 1]
        else:
            preferred = available[:3]
        chosen = [k for k in preferred if k in available]
        for k in available:
            if k not in chosen:
                chosen.append(k)
            if len(chosen) >= 3:
                break
        return sorted(chosen[:3])

    def _remap_labels_by_feature_mean(self, X, labels):
        """Mengurutkan nomor cluster pada plot kandidat agar konsisten dengan scatter.

        KMeans dapat memberi nomor cluster secara acak. Agar C0, C1, C2 tidak
        berubah makna antar grafik, label diurutkan berdasarkan rata-rata fitur
        risiko. Pada data dua fitur, kolom terakhir adalah Skor_Risiko_Presensi_Normalized.
        """
        try:
            labels = np.asarray(labels, dtype=int).reshape(-1)
            if X is None or len(labels) == 0:
                return labels
            Xdf = X.copy() if hasattr(X, "copy") else pd.DataFrame(X)
            if not isinstance(Xdf, pd.DataFrame):
                Xdf = pd.DataFrame(Xdf)
            Xdf = Xdf.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if Xdf.empty:
                return labels
            risk_col = "Skor_Risiko_Presensi_Normalized" if "Skor_Risiko_Presensi_Normalized" in Xdf.columns else Xdf.columns[-1]
            tmp = pd.DataFrame({"Cluster_Lama": labels, "Risiko": pd.to_numeric(Xdf[risk_col], errors="coerce").fillna(0.0).to_numpy()})
            order = tmp.groupby("Cluster_Lama")["Risiko"].mean().sort_values().index.tolist()
            mapping = {int(old): int(new) for new, old in enumerate(order)}
            return np.array([mapping.get(int(v), int(v)) for v in labels], dtype=int)
        except Exception:
            return np.asarray(labels, dtype=int)


    def _plot_candidate_silhouette_plots(self, parent, metrics):
        """Menampilkan kembali silhouette plot blok untuk setiap K kandidat.

        Tahap ini memang dipakai untuk membandingkan kandidat K dari Elbow,
        sehingga pengguna perlu melihat silhouette plot untuk K=2, K=3, K=4
        atau kandidat lain yang dipilih program.
        """
        try:
            table = metrics.get("candidate_table") or []
            if not table:
                return
            df = pd.DataFrame(table)
            if df.empty or "K" not in df.columns or "Silhouette" not in df.columns:
                return
            df["K"] = pd.to_numeric(df["K"], errors="coerce")
            df["Silhouette"] = pd.to_numeric(df["Silhouette"], errors="coerce")
            df = df.dropna(subset=["K", "Silhouette"]).sort_values("K")
            if df.empty:
                return
            # Bagian utama: tampilkan silhouette plot blok untuk semua kandidat K.
            data_for_kmeans = self._get_kmeans_input_df()
            X = _prepare_numeric(data_for_kmeans)
            if X is None or X.empty:
                self._info_box(parent, "Silhouette plot kandidat belum bisa dibuat karena data numerik K-Means belum tersedia. Jalankan tahap normalisasi terlebih dahulu.", "Catatan silhouette kandidat")
                return

            candidate_ks = self._candidate_k_list_for_plots(metrics, X)
            if not candidate_ks:
                candidate_ks = [int(k) for k in df["K"].dropna().astype(int).tolist() if int(k) >= 2 and int(k) < len(X)]

            self._info_box(
                parent,
                "Bagian berikut menampilkan silhouette plot untuk setiap K kandidat dari Elbow. Grafik ini dipakai sebagai pembanding visual antar kandidat K. Nomor cluster pada plot kandidat diurutkan berdasarkan rata-rata skor risiko agar lebih mudah dibaca: C0 cenderung lebih rendah, lalu meningkat ke cluster berikutnya. Pembacaan tetap dilihat bersama tabel WCSS, nilai Silhouette, dan distribusi anggota.",
                "Silhouette plot kandidat K"
            )

            for k in candidate_ks:
                if int(k) < 2 or int(k) >= len(X):
                    continue
                model = KMeans(n_clusters=int(k), random_state=42, n_init="auto")
                labels = model.fit_predict(X)
                labels = self._remap_labels_by_feature_mean(X, labels)
                fig = Figure(figsize=(9, 4.0), dpi=100)
                ax = fig.add_subplot(111)
                plot_silhouette_cluster_bars(X, labels, ax, title_prefix=f"Silhouette Plot Kandidat K={int(k)}")
                fig.tight_layout()
                self._embed_fig(parent, fig)

            self._info_box(
                parent,
                "Kandidat K dari Elbow dapat dibandingkan melalui tabel dan silhouette plot pada bagian ini. Tabel menunjukkan WCSS, nilai Silhouette, dan rasio kepadatan, sedangkan plot blok memperlihatkan bentuk pemisahan cluster untuk masing-masing K. Pada data presensi, distribusi yang tidak sama rata masih bisa wajar jika kelompok stabil lebih banyak daripada kelompok yang perlu perhatian.",
                "Cara melihat K lain"
            )
        except Exception as e:
            self._info_box(parent, f"Grafik silhouette kandidat tidak dapat dibuat: {e}", "Catatan")



    def _format_metric_value(self, key, val):
        """Format nilai metrik agar mudah dibaca pada dashboard."""
        if isinstance(val, float):
            return round(val, 4)
        if key == "silhouette_candidate_ks" and isinstance(val, (list, tuple)):
            return ", ".join(f"K={int(x)}" for x in val)
        return val

    def _candidate_selection_view(self, df):
        """Tampilan ringkas penentuan K.

        Calinski-Harabasz dan Davies-Bouldin tidak ditampilkan di tahap ini agar
        tahap Elbow & Silhouette tetap fokus pada penentuan K. Kedua metrik
        tersebut tetap muncul pada tahap Clustering Final & Evaluasi.
        """
        if df is None or df.empty:
            return pd.DataFrame()
        cols = [c for c in ["K", "Silhouette", "Kualitas", "Inertia_WCSS", "Jumlah_Anggota_Cluster", "Min_Anggota", "Max_Anggota", "Rasio_Kepadatan", "Elbow_K", "Silhouette_Tertinggi", "K_Dipakai", "Catatan_Pemilihan"] if c in df.columns]
        out = df[cols].copy()
        return out.rename(columns={
            "Inertia_WCSS": "WCSS",
            "Jumlah_Anggota_Cluster": "Distribusi_Anggota",
            "Min_Anggota": "Anggota_Terkecil",
            "Max_Anggota": "Anggota_Terbesar",
            "Rasio_Kepadatan": "Rasio_Kepadatan",
            "Silhouette_Tertinggi": "Silhouette_Maksimum",
            "K_Dipakai": "K_Acuan_Final",
            "Catatan_Pemilihan": "Catatan_Pembanding",
        })

    def _agregat_wide_monthly_view(self):
        """Menampilkan rekap bulanan dalam format lebar.

        Tabel ini menjelaskan mengapa pada data gabungan masih ada kolom seperti
        januari_Total_Hadir: kolom tersebut adalah rekap bulanan yang disimpan
        untuk menelusuri asal ringkasan global.
        """
        df = fetch_table("agregat_all", self.base_dir)
        if df is None or df.empty:
            return pd.DataFrame()
        id_cols = [c for c in ["Name", "NRP", "Departemen", "Level"] if c in df.columns]
        month_names = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september"]
        month_cols = []
        for m in month_names:
            for suffix in ["Total_Hadir", "Total_Absent", "Absen_Tanpa_Alasan", "Izin_Cuti", "Hari_Kerja_Efektif", "Avg_Nilai"]:
                col = f"{m}_{suffix}"
                if col in df.columns:
                    month_cols.append(col)
        out = df[id_cols + month_cols].copy()
        return out.rename(columns={"Name": "Nama"})

    def _agregat_global_summary_view(self):
        """Menampilkan ringkasan global yang dipakai menuju pembentukan fitur."""
        df = fetch_table("agregat_all", self.base_dir)
        if df is None or df.empty:
            return pd.DataFrame()
        cols = [c for c in [
            "Name", "NRP", "Departemen", "Level",
            "Global_Rata_Hadir", "Global_Rata_Absen", "Global_Rata_Absen_Tanpa_Alasan_Pct",
            "Global_Total_Absen_Tanpa_Alasan", "Global_Total_Izin_Cuti", "Global_Rata_Izin_Cuti_Pct",
            "Global_Total_Pulang_Awal", "Global_Total_Lembur_Plus",
            "Global_Std_Hadir", "Global_Std_Absen", "Jumlah_Bulan_Aktif", "Jumlah_Bulan_Buruk",
            "Jumlah_Bulan_Tidak_Muncul", "Indikasi_Tidak_Aktif", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi"
        ] if c in df.columns]
        out = df[cols].copy()
        return out.rename(columns={"Name": "Nama"})


    def _feature_formation_preview(self):
        df = fetch_table("fitur_kmeans_raw", self.base_dir)
        if df is None or df.empty:
            return pd.DataFrame()
        cols = [c for c in ["Name", "NRP", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi", "Skor_Atensi_Transform", "Skor_Risiko_Transform"] if c in df.columns]
        out = df[cols].copy()
        return out.rename(columns={
            "Name": "Nama",
            "Skor_Atensi_Khusus": "Skor_Atensi_Khusus_Mentah",
            "Skor_Risiko_Presensi": "Skor_Risiko_Presensi_Mentah",
            "Skor_Atensi_Transform": "Atensi_Setelah_Transformasi",
            "Skor_Risiko_Transform": "Risiko_Setelah_Transformasi",
        })

    def _normalization_before_view(self):
        before = fetch_table("fitur_kmeans_raw", self.base_dir)
        if before is None or before.empty:
            return pd.DataFrame()
        cols = [c for c in ["Name", "NRP", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi", "Skor_Atensi_Transform", "Skor_Risiko_Transform"] if c in before.columns]
        out = before[cols].copy()
        rename = {
            "Name": "Nama",
            "Skor_Atensi_Khusus": "Atensi_Sebelum",
            "Skor_Risiko_Presensi": "Risiko_Sebelum",
            "Skor_Atensi_Transform": "Atensi_Transform",
            "Skor_Risiko_Transform": "Risiko_Transform",
        }
        return out.rename(columns=rename)

    def _normalization_after_view(self):
        after = fetch_table("normalized_all", self.base_dir)
        if after is None or after.empty:
            return pd.DataFrame()
        cols = [c for c in ["Name", "NRP", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"] if c in after.columns]
        out = after[cols].copy()
        rename = {
            "Name": "Nama",
            "Skor_Atensi_Khusus": "Atensi_0_1",
            "Skor_Risiko_Presensi_Normalized": "Risiko_0_1",
        }
        return out.rename(columns=rename)

    def _normalization_compare_table(self):
        before = fetch_table("fitur_kmeans_raw", self.base_dir)
        after = fetch_table("normalized_all", self.base_dir)
        if before.empty or after.empty:
            return pd.DataFrame()
        rows=[]
        feature_pairs = [
            ("Skor_Atensi_Transform", "Skor_Atensi_Khusus", "Skor Atensi Khusus setelah transformasi"),
            ("Skor_Risiko_Transform", "Skor_Risiko_Presensi_Normalized", "Skor Risiko Presensi setelah transformasi"),
        ]
        for bfeat, afeat, label in feature_pairs:
            if bfeat not in before.columns or afeat not in after.columns:
                continue
            b=pd.to_numeric(before[bfeat], errors="coerce").fillna(0.0).to_numpy()
            a=pd.to_numeric(after[afeat], errors="coerce").fillna(0.0).to_numpy()
            rows.append({
                "Atribut": label,
                "Sebelum_Min":round(float(b.min()),4),
                "Sebelum_Max":round(float(b.max()),4),
                "Sebelum_Mean":round(float(b.mean()),4),
                "Sesudah_Min":round(float(a.min()),4),
                "Sesudah_Max":round(float(a.max()),4),
                "Sesudah_Mean":round(float(a.mean()),4)
            })
        return pd.DataFrame(rows)


    def _preview_table(self, parent, df, title="Preview"):
        tk.Label(parent, text=title, bg="white", fg=TEXT, font=("Trebuchet MS", 11, "bold")).pack(anchor="w", padx=14, pady=(10,2))
        if df is None or df.empty:
            tk.Label(parent, text="Data belum tersedia.", bg="white", fg=MUTED).pack(anchor="w", padx=14, pady=6); return
        show = df.head(22).copy()
        for col in show.columns:
            if pd.api.types.is_numeric_dtype(show[col]):
                show[col] = pd.to_numeric(show[col], errors="coerce").round(3)
        frame = tk.Frame(parent, bg="white")
        frame.pack(fill="both", expand=False, padx=14, pady=8)
        cols = list(show.columns[:12])
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=min(11, len(show)+1))
        for c in cols:
            tree.heading(c, text=c)
        self._fit_column_widths(tree, show, cols, max_width=220, min_width=90)
        for _, r in show.iterrows():
            tree.insert("", "end", values=[r.get(c, "") for c in cols])
        tree.grid(row=0, column=0, sticky="nsew")
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        y = ttk.Scrollbar(frame, orient="vertical", command=tree.yview); y.grid(row=0, column=1, sticky="ns")
        x = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview); x.grid(row=1, column=0, sticky="ew")
        tree.configure(yscrollcommand=y.set, xscrollcommand=x.set)



    def _plot_cluster(self, parent, dfc, include_sil=False):
        fig = Figure(figsize=(9, 4), dpi=100); ax = fig.add_subplot(111)
        point_df_holder = {}
        try:
            plot_cluster_scatter(dfc, ax, on_render_callback=lambda d: point_df_holder.update({"df": d}))
        except Exception:
            x = dfc.get("Skor_Atensi_Khusus", pd.Series(range(len(dfc))))
            y = dfc.get("Skor_Risiko_Presensi_Normalized", dfc.get("Cluster", 0))
            ax.scatter(x, y, c=dfc.get("Cluster", 0)); ax.set_title("Scatter Cluster")
        self._embed_fig(parent, fig)
        pts = point_df_holder.get("df")
        if pts is not None and not pts.empty:
            cols = [c for c in ["No", "Name", "Cluster", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized", "Global_Rata_Hadir", "Global_Rata_Absen"] if c in pts.columns]
            desc = pts[cols].copy()
            rename_map = {"No": "Nomor_Titik", "Name": "Nama"}
            desc = desc.rename(columns=rename_map)
            self._preview_table(parent, desc, "Keterangan nomor titik pada grafik scatter")
            self._info_box(parent, "Nomor pada grafik adalah nomor titik. Cocokkan nomor titik dengan tabel ini untuk mengetahui nama karyawan, cluster, serta nilai atribut yang digunakan pada scatter.", "Cara membaca nomor titik")

    def _embed_fig(self, parent, fig):
        frame = tk.Frame(parent, bg="white"); frame.pack(fill="both", expand=True, padx=14, pady=10)
        canvas = FigureCanvasTkAgg(fig, master=frame); canvas.draw(); canvas.get_tk_widget().pack(fill="both", expand=True)
        self._fig_refs.append(canvas)

    def cluster_summary(self, dfc):
        tmp = self._compact_presence_view(dfc, include_cluster=True).copy()
        if tmp is None or tmp.empty:
            return pd.DataFrame()

        defaults = {
            "Rata_Hadir": 0.0,
            "Rata_Absent": 0.0,
            "Rata_Absen_Tanpa_Alasan_Pct": 0.0,
            "Skor_Presensi": 0.0,
            "Skor_Atensi_Khusus": 0.0,
            "Skor_Risiko_Presensi_Normalized": 0.0,
        }
        if "Rata_Hadir" not in tmp and "Global_Rata_Hadir" in tmp:
            tmp["Rata_Hadir"] = pd.to_numeric(tmp["Global_Rata_Hadir"], errors="coerce").fillna(0.0)
        if "Rata_Absent" not in tmp and "Global_Rata_Absen" in tmp:
            tmp["Rata_Absent"] = pd.to_numeric(tmp["Global_Rata_Absen"], errors="coerce").fillna(0.0)
        if "Rata_Absen_Tanpa_Alasan_Pct" not in tmp and "Global_Rata_Absen_Tanpa_Alasan_Pct" in tmp:
            tmp["Rata_Absen_Tanpa_Alasan_Pct"] = pd.to_numeric(tmp["Global_Rata_Absen_Tanpa_Alasan_Pct"], errors="coerce").fillna(0.0)
        if "Skor_Presensi" not in tmp and "Global_Skor_Presensi" in tmp:
            tmp["Skor_Presensi"] = pd.to_numeric(tmp["Global_Skor_Presensi"], errors="coerce").fillna(0.0)
        for c, default in defaults.items():
            if c not in tmp:
                tmp[c] = default
            tmp[c] = pd.to_numeric(tmp[c], errors="coerce").fillna(default)

        grp = tmp.groupby("Cluster").agg(
            Jumlah_Karyawan=("Name", "count"),
            Rata_Atensi=("Skor_Atensi_Khusus", "mean"),
            Rata_Risiko=("Skor_Risiko_Presensi_Normalized", "mean"),
            Rata_Hadir=("Rata_Hadir", "mean"),
            Rata_Absent=("Rata_Absent", "mean"),
            Rata_Alpa_Pct=("Rata_Absen_Tanpa_Alasan_Pct", "mean"),
            Skor_Presensi=("Skor_Presensi", "mean")
        ).reset_index()

        labels = []
        for _, r in grp.iterrows():
            if r["Rata_Atensi"] >= grp["Rata_Atensi"].quantile(0.66) or r["Rata_Risiko"] >= grp["Rata_Risiko"].quantile(0.66):
                labels.append("Pola Presensi Perlu Atensi")
            elif r["Rata_Atensi"] <= grp["Rata_Atensi"].quantile(0.34) and r["Rata_Risiko"] <= grp["Rata_Risiko"].quantile(0.34):
                labels.append("Pola Presensi Stabil")
            else:
                labels.append("Pola Presensi Sedang / Dipantau")
        grp["Makna_Cluster"] = labels
        for c in ["Rata_Atensi", "Rata_Risiko", "Rata_Hadir", "Rata_Absent", "Rata_Alpa_Pct", "Skor_Presensi"]:
            if c in grp.columns:
                grp[c] = grp[c].round(3)
        return grp

    def make_insight(self, summary):
        if summary.empty:
            return "Belum ada ringkasan cluster."
        lines = []
        for _, r in summary.sort_values("Cluster").iterrows():
            lines.append(
                f"Cluster {int(r['Cluster'])} = {r['Makna_Cluster']}. "
                f"Jumlah karyawan {int(r['Jumlah_Karyawan'])}, rata-rata atensi {r['Rata_Atensi']}, "
                f"rata-rata risiko {r['Rata_Risiko']}, rata-rata hadir {r['Rata_Hadir']}, "
                f"dan rata-rata presensi tidak penuh {r['Rata_Absent']}."
            )
        stable = summary.sort_values(["Rata_Risiko", "Rata_Atensi"], ascending=[True, True]).iloc[0]
        risk = summary.sort_values(["Rata_Risiko", "Rata_Atensi"], ascending=[False, False]).iloc[0]
        lines.append(
            f"Kesimpulan: cluster dengan pola presensi paling stabil adalah Cluster {int(stable['Cluster'])} karena nilai risiko dan atensinya paling rendah. "
            f"Cluster yang perlu diprioritaskan untuk pemantauan adalah Cluster {int(risk['Cluster'])} karena nilai risiko dan/atau atensinya paling tinggi. "
            "Interpretasi ini membaca pola cluster berdasarkan atribut yang sama dengan input K-Means, bukan hanya berdasarkan satu kolom hadir atau absen."
        )
        return "\n\n".join(lines)

if __name__ == "__main__":
    App().mainloop()
