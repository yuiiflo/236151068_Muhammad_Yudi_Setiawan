import os
import re
import sqlite3
import calendar
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

DB_NAME = "absensi_karyawan.db"

MONTH_ALIASES = {
    "januari": ["januari", "january", "jan"],
    "februari": ["februari", "february", "feb"],
    "maret": ["maret", "march", "mar"],
    "april": ["april", "apr"],
    "mei": ["mei", "may"],
    "juni": ["juni", "june", "jun"],
    "juli": ["juli", "july", "jul"],
    "agustus": ["agustus", "august", "agu", "aug"],
    "september": ["september", "sept", "sep"],
    "oktober": ["oktober", "october", "okt", "oct"],
    "november": ["november", "nov"],
    "desember": ["desember", "december", "des", "dec"],
}
MONTH_ORDER = list(MONTH_ALIASES.keys())

# Kode dibuat tegas per kelompok, tanpa rentang ambigu.
PRESENT_CODES = {
    "h", "hd", "hadir", "in", "1",
    "d", "n", "d.", "n.", "ds", "dh", "d-", "n-", "d+", "n+", "otd", "otn", "nsd", "nsn",
    "rd", "rn", "t", "tr", "training"
}
UNEXCUSED_ABSENT_CODES = {"a", "absen", "alpa", "alpha", "m", "mangkir"}
LEAVE_CODES = {"al", "fb", "c", "ct", "cuti"}
PERMISSION_CODES = {"i", "izin", "s", "sakit", "so", "sd", "sn"}
UNOFFICIAL_PERMISSION_CODES = {"pn"}
WORK_RELATED_CODES = {"dl", "dinas"}
OFF_CODES = {"off", "ph", "libur", "holiday", "-", "nan", "", "0", "0.0", "b", "standby"}
INVALID_ROW_NAMES = {"SO", "SD", "P", "PN", "SN", "A", "AL", "OFF", "FB", "D", "N", "PH", "TOTAL", "JUMLAH"}

CODE_NUMERIC_MAP = {
    "H": 1.00, "HD": 1.00, "HADIR": 1.00, "IN": 1.00,
    "D": 1.00, "D.": 1.00, "N": 1.00, "N.": 1.00,
    "DS": 1.00, "DH": 1.00,
    "D-": 0.85, "N-": 0.85, "D+": 1.00, "N+": 1.00,
    "OTD": 1.00, "OTN": 1.00, "NSD": 1.00, "NSN": 1.00,
    "RD": 0.90, "RN": 0.90, "T": 0.90, "TR": 0.90, "TRAINING": 0.90,
    "DL": 0.90, "DINAS": 0.90,
    "I": 0.50, "IZIN": 0.50, "S": 0.50, "SAKIT": 0.50,
    "SO": 0.50, "SD": 0.50, "SN": 0.50,
    "C": 0.50, "CT": 0.50, "CUTI": 0.50, "AL": 0.50, "FB": 0.50,
    "P": 0.50, "PN": 0.40,
    "A": 0.00, "ABSEN": 0.00, "ALPA": 0.00, "ALPHA": 0.00,
    "M": 0.00, "MANGKIR": 0.00,
    "B": np.nan, "STANDBY": np.nan, "OFF": np.nan, "PH": np.nan, "": np.nan,
}

FEATURE_COLS_KMEANS = ["Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"]
# Pangkat transformasi dipakai sebagai penyesuaian sebaran sebelum Min-Max.
# 0.75 untuk atensi karena skor atensi sudah diringkas dengan metode max.
# 0.70 untuk risiko karena skor risiko berbobot memiliki rentang yang lebih lebar.
ATENSI_TRANSFORM_POWER = 0.75
RISIKO_TRANSFORM_POWER = 0.70


def _power_transform_series(s, power):
    """Transformasi penyeimbang sebelum Min-Max.

    Pangkat di bawah 1 dipakai untuk melembutkan nilai ekstrem tanpa menghapus
    data dan tanpa mengubah urutan skor. Angka 0.75 dan 0.70 adalah parameter
    penyesuaian pada data, bukan rumus baku K-Means.
    """
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    s = s.clip(lower=0.0)
    return np.power(s, float(power))


def db_path(base_dir=None):
    base = Path(base_dir or os.getcwd())
    return str(base / DB_NAME)


def get_conn(base_dir=None):
    return sqlite3.connect(db_path(base_dir), timeout=30, check_same_thread=False)


def detect_month(path: str) -> str:
    text = Path(path).name.lower()
    for month, aliases in MONTH_ALIASES.items():
        if any(alias in text for alias in aliases):
            return month
    return "unknown"


def _month_number(month: str) -> int:
    try:
        return MONTH_ORDER.index(str(month).lower()) + 1
    except Exception:
        return 1


def _clean_col(x):
    x = str(x).strip()
    x = re.sub(r"\s+", "_", x)
    x = re.sub(r"[^0-9A-Za-z_]+", "", x)
    return x or "col"


def _valid_text(x):
    if pd.isna(x):
        return ""
    t = str(x).strip()
    return "" if t.lower() in {"", "nan", "nat", "none"} else t


def _valid_nrp(x):
    t = _valid_text(x)
    if re.fullmatch(r"\d+\.0", t):
        t = t[:-2]
    return t if re.search(r"\d", t) else ""


def _find_header_row(filepath, sheet_name="Absent", scan_rows=35):
    preview = pd.read_excel(filepath, sheet_name=sheet_name, header=None, nrows=scan_rows)
    for idx, row in preview.iterrows():
        values = [str(v).strip().lower() for v in row.tolist() if pd.notna(v)]
        joined = " ".join(values)
        has_name = any(v in {"name", "nama", "employee name", "nama karyawan"} for v in values) or "nama" in joined or "name" in joined
        has_nrp = any("nrp" in v or "nik" in v or "nip" in v for v in values)
        has_day = any(re.fullmatch(r"\d{1,2}", v) for v in values)
        if (has_name and has_day) or (has_name and has_nrp):
            return int(idx)
    return 0


def _load_absent_sheet(filepath):
    xls = pd.ExcelFile(filepath)
    sheet = None
    for s in xls.sheet_names:
        if s.strip().lower() == "absent":
            sheet = s
            break
    if sheet is None:
        for s in xls.sheet_names:
            if "absent" in s.strip().lower():
                sheet = s
                break
    if sheet is None:
        sheet = xls.sheet_names[0]

    header = _find_header_row(filepath, sheet)
    df = pd.read_excel(filepath, sheet_name=sheet, header=header)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    df.columns = [_clean_col(c) for c in df.columns]
    return df, sheet, header


def _detect_identity_columns(df):
    lower = {c.lower(): c for c in df.columns}
    name_col = nrp_col = dept_col = level_col = None
    for key, col in lower.items():
        if name_col is None and (key in {"name", "nama"} or "nama" in key or "name" in key):
            name_col = col
        if nrp_col is None and ("nrp" in key or "nik" in key or "nip" in key or key == "id"):
            nrp_col = col
        if dept_col is None and ("dept" in key or "depart" in key or "bagian" in key):
            dept_col = col
        if level_col is None and "level" in key:
            level_col = col
    if name_col is None:
        candidates = []
        for c in df.columns:
            s = df[c].dropna().astype(str).str.strip()
            if len(s) == 0:
                continue
            alpha = s.str.contains(r"[A-Za-z]", regex=True).mean()
            uniq = s.nunique() / max(len(s), 1)
            if alpha > 0.6 and uniq > 0.4:
                candidates.append((c, alpha, uniq))
        if candidates:
            candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
            name_col = candidates[0][0]
    return nrp_col, name_col, dept_col, level_col


def _is_excel_date_serial(value):
    try:
        if pd.isna(value):
            return False
        n = float(value)
        return 20000 <= n <= 60000
    except Exception:
        return False


def _day_columns(df):
    cols = []
    for c in df.columns:
        raw = str(c).strip()
        text = raw.lower().replace("_", "")
        if re.fullmatch(r"\d{1,2}", text):
            n = int(text)
            if 1 <= n <= 31:
                cols.append(c)
                continue
        if _is_excel_date_serial(c):
            cols.append(c)
            continue
    if len(cols) < 10:
        columns = list(df.columns)
        lower = [str(c).strip().lower() for c in columns]
        def find_idx(keys):
            for i, name in enumerate(lower):
                if any(k in name for k in keys):
                    return i
            return None
        name_idx = find_idx(["name", "nama"])
        level_idx = find_idx(["level"])
        dept_idx = find_idx(["depart", "dept"])
        stop_candidates = [i for i in [level_idx, dept_idx] if i is not None]
        stop_idx = min(stop_candidates) if stop_candidates else None
        if name_idx is not None and stop_idx is not None and stop_idx > name_idx + 1:
            cols = columns[name_idx + 1:stop_idx]
        elif len(columns) >= 34:
            cols = columns[3:34]
    return cols


def _limit_day_columns_by_month(day_cols, month: str, year: int = 2025):
    if not day_cols:
        return day_cols
    try:
        month_idx = MONTH_ORDER.index(str(month).lower()) + 1
        max_day = calendar.monthrange(int(year), month_idx)[1]
        return list(day_cols)[:max_day]
    except Exception:
        return list(day_cols)


def _parse_plus_minus_code(value):
    """Membaca kode dengan keterangan jam, misalnya D+1, D-2, N+3, D-0,75, DH+7.

    Catatan: huruf tambahan setelah D/N tetap disimpan pada Kode_Asli, tetapi untuk proses
    encoding tanda + dan - dikembalikan ke kode standar D+/D-/N+/N- karena maknanya
    adalah lembur atau pulang lebih awal sesuai klarifikasi mitra.
    """
    text = "" if pd.isna(value) else str(value).strip().upper()
    text = re.sub(r"\s+", "", text)
    text = text.replace("−", "-").replace("–", "-")
    m = re.fullmatch(r"([DN])([A-Z]*)([+-])(\d+(?:[\.,]\d+)?)", text)
    if not m:
        return None
    shift, extra, sign, num = m.groups()
    try:
        jam = float(num.replace(",", "."))
    except Exception:
        jam = np.nan
    kode = f"{shift}{sign}"
    arah = "Lembur/lebih jam kerja" if sign == "+" else "Pulang lebih awal"
    signed_hour = jam if sign == "+" else -jam
    return {"kode": kode, "jam": signed_hour, "arah": arah, "extra": extra or ""}


def _standard_code(value):
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    text = re.sub(r"\s+", "", text)
    text = text.replace("−", "-").replace("–", "-")
    if text in {"NAN", "NONE"}:
        return ""
    if re.fullmatch(r"0+(\.0+)?", text):
        return "0"
    parsed = _parse_plus_minus_code(text)
    if parsed:
        return parsed["kode"]
    return text


def _code_hour_delta(raw_value):
    parsed = _parse_plus_minus_code(raw_value)
    return float(parsed["jam"]) if parsed and not pd.isna(parsed["jam"]) else 0.0


def _code_hour_status(raw_value):
    parsed = _parse_plus_minus_code(raw_value)
    return parsed["arah"] if parsed else ""


def _code_value(code):
    if code in CODE_NUMERIC_MAP:
        return CODE_NUMERIC_MAP[code]
    low = str(code).lower()
    if low in PRESENT_CODES:
        return 1.0
    if low in UNEXCUSED_ABSENT_CODES:
        return 0.0
    if low in LEAVE_CODES or low in PERMISSION_CODES:
        return 0.5
    if low in UNOFFICIAL_PERMISSION_CODES:
        return 0.4
    if low in WORK_RELATED_CODES:
        return 0.9
    if low in OFF_CODES:
        return np.nan
    return np.nan


def _code_category(code):
    up = str(code).upper()
    low = up.lower()
    if up in {"H", "HD", "HADIR", "IN", "D", "D.", "N", "N."} or low in {"h", "hd", "hadir", "in", "d", "n", "d.", "n."}:
        return "Hadir/Shift Normal"
    if up == "DS":
        return "Hadir On Site"
    if up == "DH":
        return "Hadir Head Office"
    if up in {"D+", "N+"}:
        return "Hadir Lembur/Lebih Jam Kerja"
    if up in {"D-", "N-"}:
        return "Hadir Pulang Lebih Awal"
    if up in {"OTD", "OTN", "NSD", "NSN"}:
        return "Overtime/Non Stop Penugasan"
    if up in {"RD", "RN", "T", "TR", "TRAINING", "DL", "DINAS"}:
        return "Aktivitas Kerja Reguler/Training/Dinas"
    if up in {"I", "IZIN", "S", "SAKIT", "SO", "SD", "SN", "C", "CT", "CUTI", "AL", "FB"}:
        return "Izin/Sakit/Cuti Resmi"
    if up in {"P"}:
        return "Izin Resmi"
    if up in {"PN"}:
        return "Izin Tidak Resmi"
    if up in {"A", "ABSEN", "ALPA", "ALPHA", "M", "MANGKIR"}:
        return "Absen Tanpa Alasan"
    if up in {"B", "STANDBY", "OFF", "PH", "", "0"}:
        return "Tidak Dihitung Hari Kerja"
    return "Kode Tidak Dikenal/Tidak Dihitung"


def _valid_employee_reason(name, nrp, dept, level):
    if not name:
        return "Baris tanpa nama"
    if str(name).strip().upper() in INVALID_ROW_NAMES or str(name).strip().lower() in {"name", "nama"}:
        return "Baris rekap/header, bukan karyawan"
    if not nrp:
        return "NRP kosong/tidak valid"
    if not dept and not level:
        return "Departemen dan level kosong"
    return "Valid"


def extract_raw_daily_file(filepath):
    """Membaca sheet Absent ke format harian mentah sebelum cleaning/encoding."""
    month = detect_month(filepath)
    year = 2025
    month_idx = _month_number(month)
    df, sheet, header = _load_absent_sheet(filepath)
    nrp_col, name_col, dept_col, level_col = _detect_identity_columns(df)
    days = _limit_day_columns_by_month(_day_columns(df), month, year=year)
    if not name_col:
        raise ValueError(f"Kolom nama karyawan tidak ditemukan pada {Path(filepath).name}")
    if not days:
        raise ValueError(f"Kolom tanggal/status harian tidak ditemukan pada {Path(filepath).name}")

    rows = []
    for row_no, r in df.iterrows():
        name = _valid_text(r.get(name_col, ""))
        nrp = _valid_nrp(r.get(nrp_col, "")) if nrp_col else ""
        dept = _valid_text(r.get(dept_col, "")) if dept_col else ""
        level = _valid_text(r.get(level_col, "")) if level_col else ""
        reason = _valid_employee_reason(name, nrp, dept, level)
        valid = reason == "Valid"
        for day_num, day_col in enumerate(days, start=1):
            raw_code = _valid_text(r.get(day_col, ""))
            try:
                tanggal = datetime(year, month_idx, day_num).strftime("%Y-%m-%d")
            except Exception:
                tanggal = f"{year}-{month_idx:02d}-{day_num:02d}"
            rows.append({
                "Sumber_File": Path(filepath).name,
                "Sheet": sheet,
                "Header_Row": int(header + 1),
                "Bulan": month,
                "Tanggal": tanggal,
                "Hari_Ke": int(day_num),
                "No_Baris_Sumber": int(row_no + header + 2),
                "NRP": nrp,
                "Name": name,
                "Departemen": dept,
                "Level": level,
                "Kode_Asli": raw_code,
                "Status_Cleaning": reason,
                "Is_Valid_Employee": int(valid),
            })
    out = pd.DataFrame(rows)
    meta = {"sheet": sheet, "header_row": header + 1, "day_columns": len(days), "raw_daily_rows": len(out)}
    return out, meta


def _encode_daily_df(df):
    out = df.copy()
    out["Kode_Standar"] = out["Kode_Asli"].apply(_standard_code)
    out["Kategori_Presensi"] = out["Kode_Standar"].apply(_code_category)
    out["Nilai_Encoding"] = out["Kode_Standar"].apply(_code_value)
    out["Dihitung_Hari_Kerja"] = (~pd.isna(out["Nilai_Encoding"])).astype(int)
    out["Selisih_Jam"] = out["Kode_Asli"].apply(_code_hour_delta)
    out["Keterangan_Jam"] = out["Kode_Asli"].apply(_code_hour_status)
    return out


def _monthly_summary_from_encoded(encoded):
    if encoded is None or encoded.empty:
        return pd.DataFrame()
    df = encoded.copy()
    if "Nilai_Encoding" not in df.columns:
        df = _encode_daily_df(df)
    rows = []
    id_cols = ["Bulan", "NRP", "Name", "Departemen", "Level"]
    for keys, sub in df.groupby(id_cols, dropna=False):
        bulan, nrp, name, dept, level = keys
        values = pd.to_numeric(sub["Nilai_Encoding"], errors="coerce")
        work = sub[~values.isna()].copy()
        work_values = pd.to_numeric(work["Nilai_Encoding"], errors="coerce")
        codes = sub["Kode_Standar"].astype(str).tolist()
        low_codes = [c.lower() for c in codes]
        hari_kerja = int(len(work))
        total_hadir = int(sum(1 for c in low_codes if c in PRESENT_CODES or c.upper() in {"H", "HD", "HADIR", "IN"}))
        absen_tanpa = int(sum(1 for c in low_codes if c in UNEXCUSED_ABSENT_CODES or c.upper() in {"A", "ABSEN", "ALPA", "ALPHA", "M", "MANGKIR"}))
        cuti_resmi = int(sum(1 for c in low_codes if c in LEAVE_CODES or c.upper() in {"AL", "FB", "C", "CT", "CUTI"}))
        izin_sakit = int(sum(1 for c in low_codes if c in PERMISSION_CODES or c.upper() in {"I", "IZIN", "S", "SAKIT", "SO", "SD", "SN"}))
        izin_resmi = int(sum(1 for c in low_codes if c.upper() in {"P"}))
        izin_tidak_resmi = int(sum(1 for c in low_codes if c in UNOFFICIAL_PERMISSION_CODES or c.upper() in {"PN"}))
        izin_cuti = int(cuti_resmi + izin_sakit + izin_resmi + izin_tidak_resmi)
        dinas_luar = int(sum(1 for c in low_codes if c in WORK_RELATED_CODES or c.upper() in {"DL", "DINAS"}))
        kerja_reguler = int(sum(1 for c in low_codes if c.upper() in {"RD", "RN", "T", "TR", "TRAINING"}))
        overtime_nonstop = int(sum(1 for c in low_codes if c.upper() in {"OTD", "OTN", "NSD", "NSN"}))
        lembur_plus = int(sum(1 for c in low_codes if c.upper() in {"D+", "N+"}))
        pulang_awal = int(sum(1 for c in low_codes if c.upper() in {"D-", "N-"}))
        jam_lembur_tercatat = float(pd.to_numeric(sub.get("Selisih_Jam", pd.Series(0, index=sub.index)), errors="coerce").fillna(0).clip(lower=0).sum())
        jam_pulang_awal = float((-pd.to_numeric(sub.get("Selisih_Jam", pd.Series(0, index=sub.index)), errors="coerce").fillna(0).clip(upper=0)).sum())
        standby_count = int(sum(1 for c in low_codes if c in {"b", "standby"}))
        off_ph = int(sum(1 for c in low_codes if c in OFF_CODES or c.upper() in {"OFF", "PH"}))
        total_absent = int(sum(1 for v in work_values if float(v) < 0.90)) if hari_kerja else 0
        avg_nilai = float(np.nanmean(work_values)) if hari_kerja else 0.0
        std_dev = float(np.nanstd(work_values)) if hari_kerja else 0.0
        total_nilai = float(np.nansum(work_values)) if hari_kerja else 0.0
        absent_pct = float(total_absent / hari_kerja) if hari_kerja else 0.0
        absen_tanpa_pct = float(absen_tanpa / hari_kerja) if hari_kerja else 0.0
        izin_cuti_pct = float(izin_cuti / hari_kerja) if hari_kerja else 0.0
        hadir_pct = float(total_hadir / hari_kerja) if hari_kerja else 0.0
        bulan_buruk_flag = int((hari_kerja > 0 and total_hadir <= 10) or (hari_kerja > 0 and absen_tanpa_pct >= 0.10) or (hari_kerja > 0 and absent_pct >= 0.35) or (hari_kerja > 0 and avg_nilai < 0.65))
        used_codes = [c for c in codes if c not in {"", "NAN", "NONE"}]
        kode_terbanyak, freq_kode = "", 0
        if used_codes:
            vc = pd.Series(used_codes).value_counts()
            kode_terbanyak, freq_kode = str(vc.index[0]), int(vc.iloc[0])
        rows.append({
            "Bulan": bulan, "NRP": nrp, "Name": name, "Departemen": dept, "Level": level,
            "Total_Hadir": total_hadir, "Total_Absent": total_absent,
            "Absen_Tanpa_Alasan": absen_tanpa, "Cuti_Resmi": cuti_resmi,
            "Izin_Sakit": izin_sakit, "Izin_Resmi": izin_resmi, "Izin_Tidak_Resmi": izin_tidak_resmi,
            "Hadir_Aktivitas_Count": total_hadir, "Izin_Cuti": izin_cuti,
            "Dinas_Luar": dinas_luar, "Kerja_Reguler": kerja_reguler,
            "Overtime_Nonstop": overtime_nonstop, "Lembur_Plus_Count": lembur_plus, "Pulang_Awal_Count": pulang_awal,
            "Jam_Lembur_Tercatat": round(jam_lembur_tercatat, 2), "Jam_Pulang_Awal": round(jam_pulang_awal, 2),
            "Standby_Count": standby_count,
            "OFF_PH": off_ph, "Hari_Kerja_Efektif": hari_kerja,
            "Absent_Pct": absent_pct, "Absen_Tanpa_Alasan_Pct": absen_tanpa_pct,
            "Izin_Cuti_Pct": izin_cuti_pct, "Hadir_Aktivitas_Pct": hadir_pct,
            "Avg_Nilai": avg_nilai, "Total_Nilai": total_nilai, "Std_Dev": std_dev,
            "Bulan_Buruk_Flag": bulan_buruk_flag,
            "Variasi_Kode": int(len(set(used_codes))), "Kode_Terbanyak": kode_terbanyak,
            "Freq_Kode": freq_kode,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.drop_duplicates(subset=["Bulan", "NRP", "Name"], keep="first")
    return out


def _minmax_series(s):
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    mn, mx = float(s.min()), float(s.max())
    return (s - mn) / (mx - mn) if mx - mn > 1e-12 else pd.Series(0.0, index=s.index, dtype=float)


def _feature_col(df, name, default=0.0):
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)


def _attention_score(df):
    absen = _minmax_series(_feature_col(df, "Global_Rata_Absen"))
    izin_cuti = _minmax_series(_feature_col(df, "Global_Rata_Izin_Cuti_Pct"))
    bulan_buruk = _minmax_series(_feature_col(df, "Jumlah_Bulan_Buruk")) * 0.80
    bulan_hilang = _minmax_series(_feature_col(df, "Jumlah_Bulan_Tidak_Muncul"))
    pulang_awal = _minmax_series(_feature_col(df, "Global_Total_Pulang_Awal")) * 0.70
    tidak_aktif = (_feature_col(df, "Indikasi_Tidak_Aktif") > 0).astype(float)
    score = np.maximum.reduce([absen.to_numpy(float), izin_cuti.to_numpy(float), pulang_awal.to_numpy(float), bulan_buruk.to_numpy(float), bulan_hilang.to_numpy(float), tidak_aktif.to_numpy(float)])
    return pd.Series(score, index=df.index, dtype=float)


def _risk_score(df):
    """Skor risiko presensi berbasis faktor risiko mentah yang tidak bertumpuk.

    Revisi ini menghindari double counting. Satu kejadian, misalnya alpa, tidak
    lagi sekaligus dihitung melalui total absen, hadir rendah, bulan buruk, dan
    variasi. Komponen yang dipakai adalah faktor langsung dari agregasi:
    alpa/tanpa alasan, izin/cuti/sakit, pulang awal, dan bulan tidak muncul.
    Fitur turunan seperti rendah hadir, total absen, bulan buruk, serta standar
    deviasi tetap dapat dipakai untuk analisis, tetapi bukan penalti utama skor risiko.
    """
    parts = pd.DataFrame({
        "alpa_tanpa_alasan": _feature_col(df, "Global_Rata_Absen_Tanpa_Alasan_Pct"),
        "izin_cuti": _feature_col(df, "Global_Rata_Izin_Cuti_Pct"),
        "pulang_awal": _feature_col(df, "Global_Total_Pulang_Awal"),
        "bulan_tidak_muncul": _feature_col(df, "Jumlah_Bulan_Tidak_Muncul"),
    }, index=df.index)
    for c in parts.columns:
        parts[c] = _minmax_series(parts[c])
    score = (
        3.00 * parts["alpa_tanpa_alasan"] +
        1.50 * parts["izin_cuti"] +
        1.00 * parts["pulang_awal"] +
        1.00 * parts["bulan_tidak_muncul"]
    )
    return score.astype(float)


def _build_kmeans_features(aggr):
    """Membentuk atribut klasterisasi dari hasil agregasi.

    Output pertama (fitur_kmeans_raw) berisi:
    - Skor_Atensi_Khusus dan Skor_Risiko_Presensi sebagai skor mentah dari hasil agregasi.
    - Skor_Atensi_Transform dan Skor_Risiko_Transform sebagai hasil transformasi penyeimbang.

    Output kedua (fitur_kmeans_normalized/normalized_all) berisi atribut final
    yang benar-benar dipakai K-Means setelah transformasi penyeimbang dan Min-Max.
    Dengan pemisahan ini, tahap agregasi, pembentukan atribut, transformasi, dan
    normalisasi tidak saling tumpang tindih.
    """
    if aggr is None or aggr.empty:
        return pd.DataFrame(), pd.DataFrame()
    id_cols = [c for c in ["Name", "NRP", "Departemen", "Level"] if c in aggr.columns]

    raw = aggr[id_cols].copy()
    raw["Skor_Atensi_Khusus"] = _attention_score(aggr).round(6)
    risk = _risk_score(aggr)
    raw["Skor_Risiko_Presensi"] = risk.round(6)

    # Transformasi penyeimbang dilakukan setelah skor mentah terbentuk dan sebelum Min-Max.
    # Pangkat di bawah 1 melembutkan nilai ekstrem tanpa membuang data dan tanpa mengubah urutan skor.
    raw["Skor_Atensi_Transform"] = _power_transform_series(raw["Skor_Atensi_Khusus"], ATENSI_TRANSFORM_POWER).round(6)
    raw["Skor_Risiko_Transform"] = _power_transform_series(raw["Skor_Risiko_Presensi"], RISIKO_TRANSFORM_POWER).round(6)

    norm = raw[id_cols].copy()
    norm["Skor_Atensi_Khusus"] = _minmax_series(raw["Skor_Atensi_Transform"]).round(6)
    norm["Skor_Risiko_Presensi_Normalized"] = _minmax_series(raw["Skor_Risiko_Transform"]).round(6)
    norm["Skor_Atensi_Transform"] = raw["Skor_Atensi_Transform"]
    norm["Skor_Risiko_Transform"] = raw["Skor_Risiko_Transform"]
    return raw, norm


def parse_absent_file(filepath):
    raw_daily, meta = extract_raw_daily_file(filepath)
    cleaned = raw_daily[raw_daily["Status_Cleaning"].eq("Valid")].copy()
    encoded = _encode_daily_df(cleaned)
    monthly = _monthly_summary_from_encoded(encoded)
    return monthly, meta


def reset_database(base_dir=None):
    path = db_path(base_dir)
    with get_conn(base_dir) as conn:
        conn.execute("PRAGMA busy_timeout = 30000")
        objects = conn.execute("SELECT type, name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'").fetchall()
        for obj_type, name in objects:
            safe_name = str(name).replace('"', '""')
            if obj_type == 'view':
                conn.execute(f'DROP VIEW IF EXISTS "{safe_name}"')
            else:
                conn.execute(f'DROP TABLE IF EXISTS "{safe_name}"')
        conn.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
        conn.commit()
    return path


def import_files_to_database(file_paths, base_dir=None, reset=True):
    if reset:
        reset_database(base_dir)
    logs, raw_frames = [], []
    with get_conn(base_dir) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
        for fp in file_paths:
            try:
                raw_daily, meta = extract_raw_daily_file(fp)
                if raw_daily.empty:
                    logs.append(f"[SKIP] {Path(fp).name}: data kosong")
                    continue
                month = raw_daily["Bulan"].iloc[0]
                raw_daily.to_sql(f"raw_{month}", conn, if_exists="replace", index=False)
                raw_frames.append(raw_daily)
                valid_count = int(raw_daily["Is_Valid_Employee"].sum() / max(meta["day_columns"], 1))
                logs.append(f"[OK] {Path(fp).name}: {len(raw_daily)} baris harian mentah, ±{valid_count} karyawan valid, sheet {meta['sheet']}, {meta['day_columns']} kolom hari")
            except Exception as e:
                logs.append(f"[ERROR] {Path(fp).name}: {e}")
        if raw_frames:
            raw_all = pd.concat(raw_frames, ignore_index=True)
            raw_all.to_sql("raw_daily_all", conn, if_exists="replace", index=False)
            # Alias raw_all dipertahankan agar bagian lama GUI tetap jalan, tetapi sekarang isinya benar-benar data harian mentah.
            raw_all.to_sql("raw_all", conn, if_exists="replace", index=False)
            conn.execute("INSERT OR REPLACE INTO meta VALUES('last_import', ?)", (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),))
        conn.commit()
    return logs


def table_exists(table, base_dir=None):
    with get_conn(base_dir) as conn:
        row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        return row is not None


def fetch_table(table, base_dir=None):
    if not table_exists(table, base_dir):
        return pd.DataFrame()
    with get_conn(base_dir) as conn:
        return pd.read_sql_query(f"SELECT * FROM [{table}]", conn)


def available_months(base_dir=None):
    months = []
    with get_conn(base_dir) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = {r[0] for r in rows}
    for m in MONTH_ORDER:
        if f"raw_{m}" in names:
            months.append(m)
    return months


def clean_database(base_dir=None):
    raw = fetch_table("raw_daily_all", base_dir)
    if raw.empty:
        raw = fetch_table("raw_all", base_dir)
    if raw.empty:
        raise ValueError("Data raw belum ada. Jalankan import database dulu.")
    df = raw.copy()
    for c in ["Name", "NRP", "Departemen", "Level", "Kode_Asli"]:
        if c in df.columns:
            df[c] = df[c].apply(_valid_text)
    if "Status_Cleaning" not in df.columns:
        df["Status_Cleaning"] = [
            _valid_employee_reason(r.get("Name", ""), _valid_nrp(r.get("NRP", "")), r.get("Departemen", ""), r.get("Level", ""))
            for _, r in df.iterrows()
        ]
    before_rows = len(df)
    cleaned = df[df["Status_Cleaning"].eq("Valid")].copy()
    cleaned["NRP"] = cleaned["NRP"].apply(_valid_nrp)
    cleaned = cleaned.drop_duplicates(subset=["Bulan", "NRP", "Name", "Tanggal"], keep="first")
    after_rows = len(cleaned)

    # Log pembanding sebelum-sesudah cleaning, termasuk alasan baris dibuang.
    reason_counts = df["Status_Cleaning"].fillna("Tidak diketahui").value_counts().reset_index()
    reason_counts.columns = ["Status_Cleaning", "Jumlah_Baris_Harian"]
    reason_counts["Keterangan"] = reason_counts["Status_Cleaning"].map(lambda x: "Dipertahankan" if x == "Valid" else "Dihapus saat cleaning")
    summary = pd.DataFrame([
        {"Indikator": "Baris harian sebelum cleaning", "Jumlah": int(before_rows)},
        {"Indikator": "Baris harian sesudah cleaning", "Jumlah": int(after_rows)},
        {"Indikator": "Baris tidak valid/tidak relevan yang dihapus", "Jumlah": int(before_rows - after_rows)},
        {"Indikator": "Karyawan unik sesudah cleaning", "Jumlah": int(cleaned[["NRP", "Name"]].drop_duplicates().shape[0]) if not cleaned.empty else 0},
    ])
    with get_conn(base_dir) as conn:
        cleaned.to_sql("cleaned_daily_all", conn, if_exists="replace", index=False)
        cleaned.to_sql("cleaned_all", conn, if_exists="replace", index=False)
        summary.to_sql("cleaning_summary", conn, if_exists="replace", index=False)
        reason_counts.to_sql("cleaning_log", conn, if_exists="replace", index=False)
        conn.commit()
    return cleaned


def encode_database(base_dir=None):
    cleaned = fetch_table("cleaned_daily_all", base_dir)
    if cleaned.empty:
        cleaned = clean_database(base_dir)
    encoded = _encode_daily_df(cleaned)
    before = cleaned.copy()
    before = before[[c for c in ["Bulan", "Tanggal", "NRP", "Name", "Departemen", "Level", "Kode_Asli"] if c in before.columns]]
    after = encoded[[c for c in ["Bulan", "Tanggal", "NRP", "Name", "Kode_Asli", "Kode_Standar", "Kategori_Presensi", "Nilai_Encoding", "Dihitung_Hari_Kerja", "Selisih_Jam", "Keterangan_Jam"] if c in encoded.columns]].copy()
    unknown = encoded[encoded["Kategori_Presensi"].eq("Kode Tidak Dikenal/Tidak Dihitung")].copy()
    if not unknown.empty:
        unknown_summary = (unknown.groupby(["Kode_Asli", "Kode_Standar", "Kategori_Presensi"], dropna=False)
            .size().reset_index(name="Jumlah_Baris")
            .sort_values("Jumlah_Baris", ascending=False))
        unknown_detail = unknown[[c for c in ["Bulan", "Tanggal", "NRP", "Name", "Kode_Asli", "Kode_Standar", "Kategori_Presensi"] if c in unknown.columns]].copy()
    else:
        unknown_summary = pd.DataFrame(columns=["Kode_Asli", "Kode_Standar", "Kategori_Presensi", "Jumlah_Baris"])
        unknown_detail = pd.DataFrame(columns=["Bulan", "Tanggal", "NRP", "Name", "Kode_Asli", "Kode_Standar", "Kategori_Presensi"])
    with get_conn(base_dir) as conn:
        before.to_sql("encoding_before", conn, if_exists="replace", index=False)
        encoded.to_sql("encoded_daily_all", conn, if_exists="replace", index=False)
        after.to_sql("encoding_after", conn, if_exists="replace", index=False)
        unknown_summary.to_sql("encoding_unknown_codes", conn, if_exists="replace", index=False)
        unknown_detail.to_sql("encoding_unknown_detail", conn, if_exists="replace", index=False)
        conn.commit()
    return encoded


def aggregate_database(base_dir=None):
    encoded = fetch_table("encoded_daily_all", base_dir)
    if encoded.empty:
        encoded = encode_database(base_dir)
    monthly = _monthly_summary_from_encoded(encoded)
    if monthly.empty:
        raise ValueError("Tidak ada data valid untuk agregasi.")

    id_cols = ["Name"]
    optional = ["NRP", "Departemen", "Level"]
    identity = monthly.sort_values(["Name", "Bulan"]).groupby("Name", as_index=False).first()[id_cols + [c for c in optional if c in monthly.columns]]
    value_cols = [c for c in monthly.columns if c not in {"Bulan", "NRP", "Name", "Departemen", "Level", "Kode_Terbanyak"}]
    frames = []
    used_months = [m for m in MONTH_ORDER if m in set(monthly["Bulan"].astype(str))]
    total_bulan = max(len(used_months), 1)
    for month in MONTH_ORDER:
        sub = monthly[monthly["Bulan"] == month].copy()
        if sub.empty:
            continue
        keep = id_cols + value_cols
        sub = sub[keep].copy().rename(columns={c: f"{month}_{c}" for c in value_cols})
        frames.append(sub)
    out = identity.copy()
    for fr in frames:
        out = out.merge(fr, on="Name", how="outer")

    g = monthly.groupby("Name")
    global_df = pd.DataFrame({"Name": sorted(monthly["Name"].unique())})
    global_df = global_df.merge(g["Bulan"].nunique().rename("Jumlah_Bulan_Aktif").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Total_Hadir"].mean().rename("Global_Rata_Hadir").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Total_Absent"].mean().rename("Global_Rata_Absen").reset_index(), on="Name", how="left")
    if "Pulang_Awal_Count" in monthly.columns:
        global_df = global_df.merge(g["Pulang_Awal_Count"].sum().rename("Global_Total_Pulang_Awal").reset_index(), on="Name", how="left")
        global_df = global_df.merge(g["Pulang_Awal_Count"].mean().rename("Global_Rata_Pulang_Awal").reset_index(), on="Name", how="left")
    if "Lembur_Plus_Count" in monthly.columns:
        global_df = global_df.merge(g["Lembur_Plus_Count"].sum().rename("Global_Total_Lembur_Plus").reset_index(), on="Name", how="left")
        global_df = global_df.merge(g["Lembur_Plus_Count"].mean().rename("Global_Rata_Lembur_Plus").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Absen_Tanpa_Alasan"].sum().rename("Global_Total_Absen_Tanpa_Alasan").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Absen_Tanpa_Alasan_Pct"].mean().rename("Global_Rata_Absen_Tanpa_Alasan_Pct").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Izin_Cuti"].sum().rename("Global_Total_Izin_Cuti").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Izin_Cuti_Pct"].mean().rename("Global_Rata_Izin_Cuti_Pct").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Avg_Nilai"].mean().rename("Global_Skor_Presensi").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Total_Hadir"].std(ddof=0).rename("Global_Std_Hadir").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Total_Absent"].std(ddof=0).rename("Global_Std_Absen").reset_index(), on="Name", how="left")
    global_df = global_df.merge(g["Bulan_Buruk_Flag"].sum().rename("Jumlah_Bulan_Buruk").reset_index(), on="Name", how="left")
    global_df["Total_Bulan_Dipilih"] = total_bulan
    global_df["Jumlah_Bulan_Tidak_Muncul"] = total_bulan - global_df["Jumlah_Bulan_Aktif"].fillna(0)
    global_df["Indikasi_Tidak_Aktif"] = (global_df["Jumlah_Bulan_Tidak_Muncul"] > 0).astype(int)

    out = out.merge(global_df, on="Name", how="outer").fillna(0)
    raw_features, norm_features = _build_kmeans_features(out)
    # Atribut final K-Means ikut disimpan pada agregat_all agar tab clustering dan scatter
    # menunjukkan atribut yang sama dengan proses K-Means.
    feature_cols_to_merge = [c for c in ["Name", "Skor_Atensi_Khusus", "Skor_Risiko_Presensi", "Skor_Atensi_Transform", "Skor_Risiko_Transform"] if c in raw_features.columns]
    if "Name" in feature_cols_to_merge:
        out = out.drop(columns=[c for c in feature_cols_to_merge if c != "Name" and c in out.columns], errors="ignore")
        out = out.merge(raw_features[feature_cols_to_merge], on="Name", how="left")
    with get_conn(base_dir) as conn:
        monthly.to_sql("agregat_bulanan", conn, if_exists="replace", index=False)
        out.to_sql("agregat_all", conn, if_exists="replace", index=False)
        raw_features.to_sql("fitur_kmeans_raw", conn, if_exists="replace", index=False)
        norm_features.to_sql("fitur_kmeans_normalized", conn, if_exists="replace", index=False)
        conn.commit()
    return out


def normalize_database(base_dir=None):
    aggr = fetch_table("agregat_all", base_dir)
    if aggr.empty:
        aggr = aggregate_database(base_dir)
    raw_features, norm_features = _build_kmeans_features(aggr)
    with get_conn(base_dir) as conn:
        raw_features.to_sql("fitur_kmeans_raw", conn, if_exists="replace", index=False)
        norm_features.to_sql("fitur_kmeans_normalized", conn, if_exists="replace", index=False)
        # normalized_all diarahkan ke fitur yang benar-benar dipakai K-Means.
        norm_features.to_sql("normalized_all", conn, if_exists="replace", index=False)
        conn.commit()
    return norm_features


def build_eda_statistics(base_dir=None):
    """Membangun tabel EDA dari tiga titik penting: encoding, agregat, dan fitur.

    EDA pada proyek ini tidak hanya membaca tren bulanan. Data yang dianalisis
    juga mencakup distribusi kode presensi setelah encoding dan sebaran atribut
    yang akan masuk K-Means. Dengan begitu alur EDA mengikuti pipeline program:
    data harian -> encoding -> agregasi -> fitur klasterisasi -> normalisasi.
    """
    monthly = fetch_table("agregat_bulanan", base_dir)
    if monthly.empty:
        aggregate_database(base_dir)
        monthly = fetch_table("agregat_bulanan", base_dir)
    if monthly.empty:
        raise ValueError("Data agregat bulanan belum tersedia untuk EDA.")

    encoded = fetch_table("encoded_daily_all", base_dir)
    aggr = fetch_table("agregat_all", base_dir)
    fitur = fetch_table("fitur_kmeans_raw", base_dir)

    features = [
        "Total_Hadir", "Total_Absent", "Absen_Tanpa_Alasan", "Izin_Cuti",
        "Hari_Kerja_Efektif", "Lembur_Plus_Count", "Pulang_Awal_Count",
        "Jam_Lembur_Tercatat", "Jam_Pulang_Awal", "Absent_Pct", "Absen_Tanpa_Alasan_Pct",
        "Izin_Cuti_Pct", "Hadir_Aktivitas_Pct", "Avg_Nilai", "Std_Dev",
    ]
    rows = []
    for bulan, sub in monthly.groupby("Bulan"):
        for feat in features:
            if feat not in sub.columns:
                continue
            vals = pd.to_numeric(sub[feat], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if vals.empty:
                continue
            rows.append({
                "Bulan": bulan,
                "Fitur": feat,
                "Jumlah_Data": int(len(vals)),
                "Min": float(vals.min()),
                "Max": float(vals.max()),
                "Mean": float(vals.mean()),
                "Median": float(vals.median()),
                "Variance": float(vals.var(ddof=0)),
                "Std_Dev": float(vals.std(ddof=0)),
            })
    stat = pd.DataFrame(rows)
    if not stat.empty:
        order_map = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}
        stat["_urut_bulan"] = stat["Bulan"].astype(str).str.lower().map(order_map).fillna(99).astype(int)
        stat = stat.sort_values(["_urut_bulan", "Fitur"]).drop(columns=["_urut_bulan"]).reset_index(drop=True)

    ringkas_rows = []
    for bulan, sub in monthly.groupby("Bulan"):
        ringkas_rows.append({
            "Bulan": bulan,
            "Jumlah_Karyawan": int(len(sub)),
            "Rata_Total_Hadir": float(pd.to_numeric(sub["Total_Hadir"], errors="coerce").mean()),
            "Rata_Total_Absent": float(pd.to_numeric(sub["Total_Absent"], errors="coerce").mean()),
            "Rata_Absent_Pct": float(pd.to_numeric(sub["Absent_Pct"], errors="coerce").mean()),
            "Rata_Absen_Tanpa_Alasan_Pct": float(pd.to_numeric(sub["Absen_Tanpa_Alasan_Pct"], errors="coerce").mean()),
            "Rata_Izin_Cuti_Pct": float(pd.to_numeric(sub["Izin_Cuti_Pct"], errors="coerce").mean()),
            "Rata_Hadir_Aktivitas_Pct": float(pd.to_numeric(sub["Hadir_Aktivitas_Pct"], errors="coerce").mean()),
            "Rata_Skor_Presensi": float(pd.to_numeric(sub["Avg_Nilai"], errors="coerce").mean()),
        })
    ringkas = pd.DataFrame(ringkas_rows)
    if not ringkas.empty:
        order_map = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}
        ringkas["_urut_bulan"] = ringkas["Bulan"].astype(str).str.lower().map(order_map).fillna(99).astype(int)
        ringkas = ringkas.sort_values(["_urut_bulan", "Bulan"]).drop(columns=["_urut_bulan"]).reset_index(drop=True)

    if encoded.empty:
        enc_cat = pd.DataFrame(columns=["Kategori_Presensi", "Jumlah_Baris", "Persentase"] )
        enc_code = pd.DataFrame(columns=["Kode_Standar", "Kategori_Presensi", "Nilai_Encoding", "Dihitung_Hari_Kerja", "Jumlah_Baris"] )
    else:
        total_enc = max(len(encoded), 1)
        enc_cat = (encoded.groupby("Kategori_Presensi", dropna=False)
            .size().reset_index(name="Jumlah_Baris")
            .sort_values("Jumlah_Baris", ascending=False))
        enc_cat["Persentase"] = enc_cat["Jumlah_Baris"] / total_enc * 100
        enc_code = (encoded.groupby(["Kode_Standar", "Kategori_Presensi", "Nilai_Encoding", "Dihitung_Hari_Kerja"], dropna=False)
            .size().reset_index(name="Jumlah_Baris")
            .sort_values("Jumlah_Baris", ascending=False))

    fitur_cols = [
        "Global_Rata_Hadir", "Global_Rata_Absen", "Global_Rata_Absen_Tanpa_Alasan_Pct",
        "Global_Total_Absen_Tanpa_Alasan", "Global_Total_Izin_Cuti", "Global_Rata_Izin_Cuti_Pct",
        "Global_Total_Pulang_Awal", "Global_Total_Lembur_Plus", "Global_Std_Hadir", "Global_Std_Absen",
        "Jumlah_Bulan_Aktif", "Jumlah_Bulan_Buruk", "Jumlah_Bulan_Tidak_Muncul",
        "Skor_Atensi_Khusus", "Skor_Risiko_Presensi", "Skor_Atensi_Transform", "Skor_Risiko_Transform",
    ]
    source_for_features = aggr if not aggr.empty else fitur
    fitur_rows = []
    if source_for_features is not None and not source_for_features.empty:
        for feat in fitur_cols:
            if feat not in source_for_features.columns:
                continue
            vals = pd.to_numeric(source_for_features[feat], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if vals.empty:
                continue
            fitur_rows.append({
                "Fitur": feat,
                "Jumlah_Data": int(len(vals)),
                "Min": float(vals.min()),
                "Max": float(vals.max()),
                "Mean": float(vals.mean()),
                "Median": float(vals.median()),
                "Variance": float(vals.var(ddof=0)),
                "Std_Dev": float(vals.std(ddof=0)),
            })
    fitur_stat = pd.DataFrame(fitur_rows)

    pipeline_summary = pd.DataFrame([
        {"Tahap_Data": "Data harian sesudah cleaning", "Tabel_Sumber": "cleaned_daily_all", "Jumlah_Baris": int(len(fetch_table("cleaned_daily_all", base_dir))), "Makna": "Baris presensi harian valid yang menjadi dasar encoding."},
        {"Tahap_Data": "Data harian sesudah encoding", "Tabel_Sumber": "encoded_daily_all", "Jumlah_Baris": int(len(encoded)), "Makna": "Kode presensi sudah memiliki kategori, nilai numerik, dan status hari kerja efektif."},
        {"Tahap_Data": "Agregat bulanan", "Tabel_Sumber": "agregat_bulanan", "Jumlah_Baris": int(len(monthly)), "Makna": "Ringkasan presensi per karyawan pada tiap bulan."},
        {"Tahap_Data": "Agregat global per karyawan", "Tabel_Sumber": "agregat_all", "Jumlah_Baris": int(len(aggr)), "Makna": "Rata-rata, variasi, dan indikator lintas bulan."},
        {"Tahap_Data": "Fitur klasterisasi mentah", "Tabel_Sumber": "fitur_kmeans_raw", "Jumlah_Baris": int(len(fitur)), "Makna": "Skor atensi dan risiko sebelum Min-Max yang dianalisis sebelum masuk K-Means."},
    ])

    with get_conn(base_dir) as conn:
        stat.to_sql("eda_statistik", conn, if_exists="replace", index=False)
        ringkas.to_sql("eda_ringkasan_bulanan", conn, if_exists="replace", index=False)
        enc_cat.to_sql("eda_encoding_kategori", conn, if_exists="replace", index=False)
        enc_code.to_sql("eda_encoding_kode", conn, if_exists="replace", index=False)
        fitur_stat.to_sql("eda_fitur_statistik", conn, if_exists="replace", index=False)
        pipeline_summary.to_sql("eda_ringkasan_pipeline", conn, if_exists="replace", index=False)
        conn.commit()
    return stat


def normalize_all_files(file_paths, min_months=1, max_months=12):
    base_dir = os.getcwd()
    import_files_to_database(file_paths, base_dir=base_dir, reset=True)
    months = available_months(base_dir)
    if len(months) < min_months:
        raise ValueError(f"Bulan valid hanya {len(months)}. Minimal {min_months} bulan.")
    clean_database(base_dir)
    aggregate_database(base_dir)
    build_eda_statistics(base_dir)
    df_norm = normalize_database(base_dir)
    out_dir = Path(base_dir) / "output_normalized"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"Normalized_Presensi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    df_norm.to_excel(out_path, index=False)
    return df_norm, str(out_path), months
