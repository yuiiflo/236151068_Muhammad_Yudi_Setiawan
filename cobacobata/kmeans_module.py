import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import MinMaxScaler

ID_COLS = {"Name", "Nama", "NRP", "Departemen", "Level", "Cluster"}
# Parameter transformasi yang mengikuti pembentukan fitur pada tahap agregasi.
# Angka ini bukan rumus K-Means, tetapi penyesuaian sebaran sebelum Min-Max.
ATENSI_TRANSFORM_POWER = 0.75
RISIKO_TRANSFORM_POWER = 0.70


def _safe_numeric_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame(index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default).astype(float)
    return pd.Series(default, index=df.index, dtype=float)



def _minmax_series(s: pd.Series) -> pd.Series:
    """Mengubah satu kolom numerik ke rentang 0-1 dengan aman."""
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    mn, mx = float(s.min()), float(s.max())
    return (s - mn) / (mx - mn) if mx - mn > 1e-12 else pd.Series(0.0, index=s.index, dtype=float)


def _power_transform_series(s: pd.Series, power: float) -> pd.Series:
    """Transformasi penyeimbang sebelum Min-Max.

    Pangkat < 1 melembutkan nilai ekstrem tanpa membuang data. Urutan skor tetap
    sama, sehingga data dengan risiko lebih tinggi tetap berada lebih tinggi.
    """
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
    s = s.clip(lower=0.0)
    return pd.Series(np.power(s.to_numpy(dtype=float), float(power)), index=s.index, dtype=float)


def _attention_score_from_raw(df: pd.DataFrame) -> pd.Series:
    """Skor atensi khusus untuk menyatukan beberapa bentuk masalah presensi.

    Tujuannya agar kondisi berbeda seperti sering cuti/absen dan indikasi tidak aktif
    tetap terbaca sebagai kelompok yang perlu perhatian, bukan hanya terpisah sebagai
    singleton. Skor ini dibentuk dari indikator yang sudah ada pada data agregat:
    rata-rata absen, izin/cuti, bulan buruk, bulan tidak muncul, dan indikasi tidak aktif.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)

    absen = _minmax_series(_col(df, "Global_Rata_Absen"))
    izin_cuti = _minmax_series(_col(df, "Global_Rata_Izin_Cuti_Pct"))
    bulan_buruk = _minmax_series(_col(df, "Jumlah_Bulan_Buruk")) * 0.80
    bulan_hilang = _minmax_series(_col(df, "Jumlah_Bulan_Tidak_Muncul"))
    pulang_awal = _minmax_series(_col(df, "Global_Total_Pulang_Awal")) * 0.70
    tidak_aktif = (_col(df, "Indikasi_Tidak_Aktif") > 0).astype(float)

    score = np.maximum.reduce([
        absen.to_numpy(dtype=float),
        izin_cuti.to_numpy(dtype=float),
        pulang_awal.to_numpy(dtype=float),
        bulan_buruk.to_numpy(dtype=float),
        bulan_hilang.to_numpy(dtype=float),
        tidak_aktif.to_numpy(dtype=float),
    ])
    return pd.Series(score, index=df.index, dtype=float)


def _risk_score_from_raw(df: pd.DataFrame) -> pd.Series:
    """Skor risiko presensi berbasis faktor risiko mentah yang tidak bertumpuk.

    Skor ini dipakai sebagai fallback bila data belum memiliki kolom skor risiko.
    Formula direvisi agar satu kejadian tidak mendapat penalti berulang melalui
    beberapa turunan fitur sekaligus. Komponen utama yang dipakai adalah faktor
    langsung dari agregasi: alpa/tanpa alasan, izin/cuti/sakit, pulang awal, dan
    bulan tidak muncul.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)

    parts = pd.DataFrame({
        "alpa_tanpa_alasan": _col(df, "Global_Rata_Absen_Tanpa_Alasan_Pct"),
        "izin_cuti": _col(df, "Global_Rata_Izin_Cuti_Pct"),
        "pulang_awal": _col(df, "Global_Total_Pulang_Awal"),
        "bulan_tidak_muncul": _col(df, "Jumlah_Bulan_Tidak_Muncul"),
    }, index=df.index)

    for c in parts.columns:
        mn, mx = float(parts[c].min()), float(parts[c].max())
        parts[c] = (parts[c] - mn) / (mx - mn) if mx - mn > 1e-12 else 0.0

    score = (
        3.00 * parts["alpa_tanpa_alasan"] +
        1.50 * parts["izin_cuti"] +
        1.00 * parts["pulang_awal"] +
        1.00 * parts["bulan_tidak_muncul"]
    )
    return score.astype(float)


def _prepare_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Membentuk dua atribut final yang benar-benar dipakai K-Means.

    Urutannya dibuat eksplisit:
    1. Jika data sudah memuat atribut hasil normalisasi, gunakan langsung.
    2. Jika data memuat hasil transformasi, lakukan Min-Max pada hasil transformasi.
    3. Jika data baru memuat skor mentah, lakukan transformasi penyeimbang lalu Min-Max.
    4. Jika data hanya memuat fitur agregasi, bentuk skor dari fitur agregasi, lakukan
       transformasi penyeimbang, lalu normalisasi.

    Dengan cara ini, normalisasi tidak disembunyikan ulang pada tahap clustering.
    Input K-Means tetap dua atribut: Skor_Atensi_Khusus dan
    Skor_Risiko_Presensi_Normalized.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    final_cols = ["Skor_Atensi_Khusus", "Skor_Risiko_Presensi_Normalized"]
    base = pd.DataFrame(index=df.index)

    if all(c in df.columns for c in final_cols):
        base = df[final_cols].copy()
    elif all(c in df.columns for c in ["Skor_Atensi_Transform", "Skor_Risiko_Transform"]):
        base["Skor_Atensi_Khusus"] = _minmax_series(_col(df, "Skor_Atensi_Transform"))
        base["Skor_Risiko_Presensi_Normalized"] = _minmax_series(_col(df, "Skor_Risiko_Transform"))
    elif "Skor_Atensi_Khusus" in df.columns and "Skor_Risiko_Presensi" in df.columns:
        atensi_t = _power_transform_series(_col(df, "Skor_Atensi_Khusus"), ATENSI_TRANSFORM_POWER)
        risiko_t = _power_transform_series(_col(df, "Skor_Risiko_Presensi"), RISIKO_TRANSFORM_POWER)
        base["Skor_Atensi_Khusus"] = _minmax_series(atensi_t)
        base["Skor_Risiko_Presensi_Normalized"] = _minmax_series(risiko_t)
    else:
        atensi_t = _power_transform_series(_attention_score_from_raw(df), ATENSI_TRANSFORM_POWER)
        risiko_t = _power_transform_series(_risk_score_from_raw(df), RISIKO_TRANSFORM_POWER)
        base["Skor_Atensi_Khusus"] = _minmax_series(atensi_t)
        base["Skor_Risiko_Presensi_Normalized"] = _minmax_series(risiko_t)

    base = base.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    keep = [c for c in base.columns if float(base[c].std(ddof=0)) > 1e-12]
    base = base[keep] if keep else base

    if base.empty:
        numeric_cols = [c for c in df.columns if c not in ID_COLS and "Cluster" not in str(c)]
        base = _safe_numeric_frame(df, numeric_cols)
        if not base.empty:
            arr = MinMaxScaler().fit_transform(base)
            base = pd.DataFrame(arr, columns=list(base.columns), index=df.index)

    return base

def _estimate_elbow_k(inertia_map: dict) -> int | None:
    if not inertia_map or len(inertia_map) < 3:
        return None
    ks = np.array(sorted(inertia_map.keys()), dtype=float)
    ys = np.array([float(inertia_map[int(k)]) for k in ks], dtype=float)
    x1, y1 = ks[0], ys[0]
    x2, y2 = ks[-1], ys[-1]
    denom = np.hypot(y2 - y1, x2 - x1)
    if denom == 0:
        return int(ks[0])
    distances = np.abs((y2 - y1) * ks - (x2 - x1) * ys + x2 * y1 - y2 * x1) / denom
    return int(ks[int(np.argmax(distances))])




def _candidate_ks_from_elbow(elbow_k: int | None, available_ks: list[int], max_candidates: int = 3) -> list[int]:
    """Menentukan K kandidat dari hasil Elbow untuk diuji Silhouette.

    K=1 dapat muncul pada grafik WCSS, tetapi tidak dapat diuji memakai
    Silhouette karena Silhouette membutuhkan minimal dua cluster. Jika titik
    elbow berada pada K=2, kandidat yang diuji adalah K=2, K=3, dan K=4
    selama nilai tersebut tersedia. Jika titik elbow lebih besar, kandidat
    diambil di sekitar titik siku.
    """
    available = sorted(int(k) for k in available_ks if int(k) >= 2)
    if not available:
        return []
    if elbow_k is None:
        return available[:max_candidates]
    e = int(elbow_k)
    if e <= 2:
        preferred = [2, 3, 4]
    else:
        preferred = [e - 1, e, e + 1]
    chosen = [k for k in preferred if k in available]
    for k in available:
        if k not in chosen:
            chosen.append(k)
        if len(chosen) >= max_candidates:
            break
    return sorted(chosen[:max_candidates])


def _filter_candidate_metrics(candidate_metrics: dict, candidate_ks: list[int]) -> dict:
    return {int(k): candidate_metrics[int(k)] for k in candidate_ks if int(k) in candidate_metrics}


def _build_wcss_table(candidate_metrics: dict, elbow_k: int | None) -> list[dict]:
    rows = []
    for k in sorted(candidate_metrics.keys()):
        m = candidate_metrics[k]
        rows.append({
            "K": int(k),
            "Inertia_WCSS": round(float(m.get("inertia", 0.0)), 4),
            "Elbow_K": "Ya" if elbow_k == k else "Tidak",
        })
    return rows


def _cluster_counts(labels: np.ndarray, k: int | None = None) -> list[int]:
    labels = np.asarray(labels, dtype=int)
    if k is None:
        k = int(labels.max()) + 1 if len(labels) else 0
    return np.bincount(labels, minlength=int(k)).astype(int).tolist()




def _distribution_balance_ratio(counts: list[int]) -> float:
    """Mengukur keseimbangan/kepadatan anggota cluster.

    Nilai 1 berarti anggota sangat rata, semakin dekat 0 berarti makin tidak seimbang.
    Rumus sederhana: anggota terkecil / anggota terbesar.
    """
    counts = [int(c) for c in (counts or []) if int(c) >= 0]
    if not counts or max(counts) <= 0:
        return 0.0
    return float(min(counts) / max(counts))


def _select_k_by_silhouette_and_distribution(candidate_metrics: dict, vals: dict, min_cluster_size: int = 2, silhouette_margin: float = 0.12, min_silhouette_quality: float = 0.50) -> tuple[int, int, float]:
    """Memilih K final dari nilai Silhouette, dengan distribusi sebagai bahan baca.

    Untuk data presensi, cluster tidak harus sama rata. Dalam kondisi perusahaan,
    kelompok presensi stabil memang bisa lebih banyak daripada kelompok yang perlu
    perhatian. Karena itu distribusi anggota tetap ditampilkan, tetapi tidak
    otomatis mengalahkan K dengan Silhouette terbaik selama tidak ada cluster
    tunggal yang membuat hasil sulit dibaca.
    """
    clean_vals = {int(k): float(v) for k, v in (vals or {}).items() if v is not None}
    if not clean_vals:
        raise ValueError("Tidak ada nilai silhouette yang dapat dibandingkan.")

    # Prioritas utama: K dengan Silhouette tertinggi pada kandidat yang masih layak.
    eligible = []
    for k, sil in clean_vals.items():
        counts = candidate_metrics.get(int(k), {}).get("counts", []) or []
        if counts and min(counts) >= int(min_cluster_size):
            eligible.append(int(k))

    if not eligible:
        eligible = list(clean_vals.keys())

    selected_k = int(max(eligible, key=lambda kk: (float(clean_vals.get(int(kk), 0.0)), _distribution_balance_ratio(candidate_metrics.get(int(kk), {}).get("counts", [])), -int(kk))))
    best_silhouette_k = int(max(clean_vals, key=clean_vals.get))
    best_score = float(clean_vals[best_silhouette_k])
    return selected_k, best_silhouette_k, best_score


def _quality_label(score):
    if score is None:
        return "Tidak tersedia"
    score = float(score)
    if score >= 0.70:
        return "Sangat baik"
    if score >= 0.50:
        return "Baik"
    if score >= 0.30:
        return "Cukup"
    if score >= 0.00:
        return "Rendah / cluster masih beririsan"
    return "Tidak baik / perlu cek fitur atau K"


def _fit_kmeans(df_num: pd.DataFrame, k: int):
    km = KMeans(n_clusters=int(k), random_state=42, n_init=10, algorithm="lloyd")
    labels = km.fit_predict(df_num)
    return km, labels


def _calc_scores(df_num: pd.DataFrame, labels: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=int)
    unique_count = len(np.unique(labels))
    if unique_count <= 1 or unique_count >= len(labels):
        return {"silhouette": None, "calinski_harabasz": None, "davies_bouldin": None}
    return {
        "silhouette": float(silhouette_score(df_num, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(df_num, labels)),
        "davies_bouldin": float(davies_bouldin_score(df_num, labels)),
    }


def _build_candidate_table(candidate_metrics: dict, elbow_k: int | None, selected_k: int, best_silhouette_k: int | None = None):
    rows = []
    silhouettes = [m.get("silhouette") for m in candidate_metrics.values() if m.get("silhouette") is not None]
    best_sil = max(silhouettes) if silhouettes else None
    if best_silhouette_k is None and best_sil is not None:
        for kk, mm in candidate_metrics.items():
            if mm.get("silhouette") is not None and abs(float(mm.get("silhouette")) - float(best_sil)) < 1e-12:
                best_silhouette_k = int(kk)
                break

    for k in sorted(candidate_metrics.keys()):
        m = candidate_metrics[k]
        sil = m.get("silhouette")
        counts = m.get("counts", []) or []
        min_member = int(min(counts)) if counts else 0
        max_member = int(max(counts)) if counts else 0
        balance = _distribution_balance_ratio(counts)
        if selected_k == k:
            status = "Catatan: dipakai sebagai K final karena nilai Silhouette paling kuat pada kandidat yang layak. Distribusi anggota tetap dibaca sebagai konteks; pada data presensi, wajar jika kelompok stabil lebih banyak daripada kelompok berisiko."
        elif min_member <= 1:
            status = "Catatan: terdapat cluster dengan anggota tunggal, sehingga kurang nyaman dipakai untuk membaca karakter kelompok."
        elif best_silhouette_k is not None and int(best_silhouette_k) == int(k):
            status = "Catatan: nilai Silhouette kandidat ini paling tinggi, tetapi tetap dibaca bersama distribusi anggota dan konteks data."
        elif best_sil is not None and sil is not None and float(sil) < float(best_sil):
            status = "Catatan: menjadi pembanding. Distribusinya bisa lebih rata, tetapi nilai pemisahan cluster lebih rendah daripada kandidat terbaik."
        else:
            status = "Catatan: digunakan sebagai pembanding pada evaluasi Elbow, Silhouette, dan distribusi anggota."
        rows.append({
            "K": int(k),
            "Silhouette": None if sil is None else round(float(sil), 4),
            "Kualitas": _quality_label(sil),
            "Inertia_WCSS": round(float(m.get("inertia", 0.0)), 4),
            "Jumlah_Anggota_Cluster": ", ".join(str(x) for x in counts),
            "Min_Anggota": min_member,
            "Max_Anggota": max_member,
            "Rasio_Kepadatan": round(float(balance), 3),
            "Elbow_K": "Ya" if elbow_k == k else "Tidak",
            "Silhouette_Tertinggi": "Ya" if (best_sil is not None and sil is not None and abs(float(sil) - float(best_sil)) < 1e-12) else "Tidak",
            "K_Dipakai": "Ya" if selected_k == k else "Tidak",
            "Catatan_Pemilihan": status,
        })
    return rows

def _evaluate_all_k(df_num: pd.DataFrame, k_min=2, k_max=8):
    n = len(df_num)
    k_min = int(k_min)
    k_max = int(k_max)
    if k_min < 1:
        raise ValueError("Jumlah cluster minimal adalah 1.")
    if k_max < k_min:
        raise ValueError("K akhir harus lebih besar atau sama dengan K awal.")
    k_max = min(k_max, n - 1)
    if k_max < k_min:
        raise ValueError("Jumlah data terlalu sedikit untuk rentang K yang dipilih.")

    candidate_metrics, models = {}, {}
    for k in range(int(k_min), k_max + 1):
        km, labels = _fit_kmeans(df_num, k)
        scores = _calc_scores(df_num, labels)
        counts = _cluster_counts(labels, k)
        candidate_metrics[k] = {
            "inertia": float(km.inertia_),
            "counts": counts,
            **scores,
        }
        models[k] = {"model": km, "labels": labels}
    return candidate_metrics, models


def _reorder_clusters_by_risk(df_out: pd.DataFrame) -> pd.DataFrame:
    if "Cluster" not in df_out.columns or df_out.empty:
        return df_out
    risk_means = df_out.groupby("Cluster")["Skor_Risiko_Presensi"].mean().sort_values()
    mapping = {old: new for new, old in enumerate(risk_means.index.tolist())}
    df_out["Cluster"] = df_out["Cluster"].map(mapping).astype(int)
    return df_out



def _silhouette_status(score):
    if score is None or pd.isna(score):
        return "Tidak tersedia"
    score = float(score)
    if score >= 0.50:
        return "Baik"
    if score >= 0.30:
        return "Cukup"
    if score >= 0.00:
        return "Lemah / dekat cluster lain"
    return "Negatif / perlu cek"


def _attach_silhouette_tables(df_out: pd.DataFrame, df_num: pd.DataFrame, labels: np.ndarray, metrics: dict) -> dict:
    """Menyimpan detail silhouette per data dan ringkasan per cluster ke metrics."""
    try:
        labels = np.asarray(labels, dtype=int)
        unique_count = len(np.unique(labels))
        if unique_count <= 1 or unique_count >= len(labels):
            metrics["silhouette_detail"] = []
            metrics["silhouette_cluster_summary"] = []
            return metrics
        vals = silhouette_samples(df_num, labels)
        detail = pd.DataFrame({
            "Name": df_out.get("Name", pd.Series(range(len(labels)))).astype(str).to_numpy(),
            "Cluster": labels,
            "Silhouette": vals,
        })
        detail["Status"] = detail["Silhouette"].apply(_silhouette_status)
        summary = detail.groupby("Cluster").agg(
            Jumlah_Anggota=("Name", "count"),
            Silhouette_Min=("Silhouette", "min"),
            Silhouette_Max=("Silhouette", "max"),
            Silhouette_Mean=("Silhouette", "mean"),
        ).reset_index()
        summary["Status"] = summary["Silhouette_Mean"].apply(_silhouette_status)
        detail["Silhouette"] = detail["Silhouette"].round(4)
        for c in ["Silhouette_Min", "Silhouette_Max", "Silhouette_Mean"]:
            summary[c] = summary[c].round(4)
        metrics["silhouette_detail"] = detail.sort_values(["Cluster", "Silhouette"]).to_dict(orient="records")
        metrics["silhouette_cluster_summary"] = summary.to_dict(orient="records")
        low = summary[pd.to_numeric(summary["Silhouette_Mean"], errors="coerce") < 0.30]
        if not low.empty:
            metrics.setdefault("warnings", []).append("Ada cluster dengan rata-rata silhouette di bawah 0,30. Interpretasi cluster tersebut perlu hati-hati.")
        neg = detail[pd.to_numeric(detail["Silhouette"], errors="coerce") < 0]
        if not neg.empty:
            metrics.setdefault("warnings", []).append("Ada anggota cluster bernilai silhouette negatif. Cek kemungkinan anggota lebih dekat ke cluster lain.")
    except Exception as exc:
        metrics.setdefault("warnings", []).append(f"Detail silhouette tidak dapat dibuat: {exc}")
    return metrics

def _attach_result(df: pd.DataFrame, df_num: pd.DataFrame, labels: np.ndarray, metrics: dict):
    df_out = df.copy()
    df_out["Cluster"] = np.asarray(labels, dtype=int)
    # Simpan atribut yang benar-benar dipakai K-Means agar tabel dan scatter selaras dengan proses clustering.
    for c in df_num.columns:
        df_out[c] = pd.to_numeric(df_num[c], errors="coerce").fillna(0.0).round(6).to_numpy()
    # Pertahankan skor risiko mentah dari tahap pembentukan atribut jika sudah tersedia.
    # Jika input hanya berisi data agregasi lama tanpa skor mentah, baru hitung ulang dari fitur agregasi.
    if "Skor_Risiko_Presensi" in df.columns:
        df_out["Skor_Risiko_Presensi"] = pd.to_numeric(df["Skor_Risiko_Presensi"], errors="coerce").fillna(0.0).round(4)
    else:
        df_out["Skor_Risiko_Presensi"] = _risk_score_from_raw(df).round(4)
    if "Skor_Risiko_Presensi_Normalized" not in df_out.columns:
        df_out["Skor_Risiko_Presensi_Normalized"] = _minmax_series(df_out["Skor_Risiko_Presensi"]).round(6)
    df_out = _reorder_clusters_by_risk(df_out)

    final_labels = df_out["Cluster"].to_numpy(dtype=int)
    metrics["cluster_counts"] = _cluster_counts(final_labels, len(np.unique(final_labels)))
    metrics["best_k"] = len(np.unique(final_labels))
    metrics = _attach_silhouette_tables(df_out, df_num, final_labels, metrics)
    df_out.attrs["metrics"] = metrics
    df_out.attrs["X"] = df_num.reset_index(drop=True)
    df_out.attrs["labels"] = final_labels
    return df_out, metrics


def _inertia_from_labels(df_num: pd.DataFrame, labels: np.ndarray) -> float:
    """Menghitung WCSS/inertia dari label cluster yang sudah terbentuk."""
    if df_num is None or df_num.empty:
        return 0.0
    labels = np.asarray(labels, dtype=int)
    X = df_num.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    total = 0.0
    for lab in np.unique(labels):
        members = X[labels == lab]
        if len(members) == 0:
            continue
        centroid = members.mean(axis=0)
        total += float(((members - centroid) ** 2).sum())
    return total


def _final_metrics(df_num: pd.DataFrame, labels: np.ndarray, selected_k: int, mode: str, extra=None):
    scores = _calc_scores(df_num, labels)
    counts = _cluster_counts(labels, selected_k)
    metrics = {
        "best_k": int(selected_k),
        "inertia": float(_inertia_from_labels(df_num, labels)),
        "cluster_counts": counts,
        "feature_columns": list(df_num.columns),
        "mode": mode,
        "warnings": [],
        "silhouette": scores.get("silhouette"),
        "silhouette_kualitas": _quality_label(scores.get("silhouette")),
        "calinski_harabasz": scores.get("calinski_harabasz"),
        "davies_bouldin": scores.get("davies_bouldin"),
    }
    if int(selected_k) == 1:
        metrics["warnings"].append("K=1 hanya membentuk satu cluster, sehingga Silhouette, Calinski-Harabasz, dan Davies-Bouldin tidak dapat dihitung.")
    if any(c == 1 for c in counts):
        metrics["warnings"].append("Ada cluster berisi 1 anggota. Hasil tetap valid secara K-Means, tetapi interpretasinya perlu hati-hati.")
    if extra:
        metrics.update(extra)
    return metrics


def run_kmeans_manual(df: pd.DataFrame, k: int):
    df_num = _prepare_numeric(df)
    if df_num.empty:
        raise ValueError("Fitur numerik untuk K-Means belum tersedia. Jalankan normalisasi dulu.")
    k = int(k)
    if k < 1:
        raise ValueError("Jumlah cluster minimal adalah 1.")
    if len(df_num) <= k:
        raise ValueError("Jumlah data harus lebih besar dari jumlah cluster (K).")

    candidate_metrics, models = _evaluate_all_k(df_num, k, k)
    if k not in models:
        km, labels = _fit_kmeans(df_num, k)
        candidate_metrics[k] = {"inertia": float(km.inertia_), "counts": _cluster_counts(labels, k), **_calc_scores(df_num, labels)}
        models[k] = {"model": km, "labels": labels}
    labels = models[k]["labels"]

    inertia_map = {kk: vv["inertia"] for kk, vv in candidate_metrics.items()}
    elbow_k = _estimate_elbow_k(inertia_map)
    vals = {kk: vv.get("silhouette") for kk, vv in candidate_metrics.items() if vv.get("silhouette") is not None}
    best_sil_k = int(max(vals, key=vals.get)) if vals else None
    healthy_vals = {kk: vv for kk, vv in vals.items() if min(candidate_metrics[kk].get("counts", [0])) >= 2}
    best_healthy_k = int(max(healthy_vals, key=healthy_vals.get)) if healthy_vals else None

    metrics = _final_metrics(df_num, labels, k, mode="satu_k", extra={
        "requested_k": int(k),
        "elbow_k": elbow_k,
        "best_silhouette_k": best_sil_k,
        "best_healthy_k": best_healthy_k,
        "silhouette_per_k": {kk: vv.get("silhouette") for kk, vv in candidate_metrics.items()},
        "inertia_per_k": inertia_map,
        "cluster_counts_per_k": {kk: vv.get("counts") for kk, vv in candidate_metrics.items()},
        "candidate_table": _build_candidate_table(candidate_metrics, elbow_k, k),
        "selection_note": "Mode satu K digunakan sesuai nilai K yang dipilih pengguna. Label cluster dihitung dengan K-Means murni, kemudian nomor cluster diurutkan berdasarkan skor risiko presensi agar mudah diinterpretasikan.",
    })
    return _attach_result(df, df_num, labels, metrics)


def run_kmeans_auto(df: pd.DataFrame, k_min=1, k_max=8, tie_eps=1e-9, min_cluster_size=2):
    df_num = _prepare_numeric(df)
    if df_num.empty:
        raise ValueError("Fitur numerik untuk K-Means belum tersedia. Jalankan normalisasi dulu.")

    # Tahap 1: hitung WCSS/Elbow pada rentang K. K=1 boleh dipakai untuk WCSS.
    candidate_metrics, models = _evaluate_all_k(df_num, k_min, k_max)
    inertia_map = {kk: vv["inertia"] for kk, vv in candidate_metrics.items()}
    elbow_k = _estimate_elbow_k(inertia_map)

    # Tahap 2: tentukan K kandidat dari titik elbow, lalu uji Silhouette hanya pada kandidat tersebut.
    silhouette_candidate_ks = _candidate_ks_from_elbow(elbow_k, list(candidate_metrics.keys()), max_candidates=3)
    silhouette_metrics = _filter_candidate_metrics(candidate_metrics, silhouette_candidate_ks)

    vals = {
        kk: vv.get("silhouette")
        for kk, vv in silhouette_metrics.items()
        if vv.get("silhouette") is not None and min(vv.get("counts", [0])) >= int(min_cluster_size)
    }
    if not vals:
        vals = {kk: vv.get("silhouette") for kk, vv in silhouette_metrics.items() if vv.get("silhouette") is not None}
    if not vals:
        raise ValueError("K-Means gagal: silhouette tidak bisa dihitung pada K kandidat.")

    # Tahap 3: pilih K final dari nilai Silhouette terbaik pada kandidat yang layak.
    # Distribusi anggota tetap ditampilkan sebagai konteks pembacaan, tetapi cluster
    # tidak wajib sama rata. Pada data presensi perusahaan, mayoritas karyawan bisa
    # berada pada cluster stabil dan sebagian kecil pada cluster yang perlu perhatian.
    best_k, best_silhouette_k, best_score = _select_k_by_silhouette_and_distribution(
        silhouette_metrics,
        vals,
        min_cluster_size=min_cluster_size,
        silhouette_margin=0.12,
        min_silhouette_quality=0.50,
    )
    labels = models[best_k]["labels"]

    balance_per_k = {kk: _distribution_balance_ratio(candidate_metrics[kk].get("counts", [])) for kk in silhouette_candidate_ks if kk in candidate_metrics}
    best_distribution_k = None
    if balance_per_k:
        best_distribution_k = int(max(balance_per_k, key=balance_per_k.get))
    metrics = _final_metrics(df_num, labels, best_k, mode="penentuan_k", extra={
        "elbow_k": elbow_k,
        "silhouette_candidate_ks": silhouette_candidate_ks,
        "best_silhouette_k": int(best_silhouette_k),
        "best_healthy_k": best_k if min(candidate_metrics[best_k].get("counts", [0])) >= int(min_cluster_size) else None,
        "best_distribution_k": best_distribution_k,
        "silhouette_best_score": float(best_score),
        "silhouette_distribution_margin": 0.12,
        "balance_ratio_per_k": balance_per_k,
        "silhouette_per_k": {kk: candidate_metrics[kk].get("silhouette") for kk in silhouette_candidate_ks if kk in candidate_metrics},
        "inertia_per_k": inertia_map,
        "cluster_counts_per_k": {kk: candidate_metrics[kk].get("counts") for kk in silhouette_candidate_ks if kk in candidate_metrics},
        "wcss_table": _build_wcss_table(candidate_metrics, elbow_k),
        "candidate_table": _build_candidate_table(silhouette_metrics, elbow_k, best_k, best_silhouette_k),
        "selection_note": "K final dipilih dari nilai Silhouette terbaik pada kandidat yang layak. Distribusi anggota tetap ditampilkan untuk membaca kewajaran hasil, tetapi cluster tidak harus sama rata. Pada data presensi, kelompok karyawan yang stabil memang bisa lebih besar daripada kelompok yang perlu perhatian.",
    })
    return _attach_result(df, df_num, labels, metrics)
