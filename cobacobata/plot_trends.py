import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples



def plot_cluster_scatter(df_cluster, ax, on_click_callback=None, on_render_callback=None):
    """Scatter cluster memakai atribut yang sama dengan input K-Means.

    Sumbu X = Skor_Atensi_Khusus.
    Sumbu Y = Skor_Risiko_Presensi_Normalized.
    Kolom global hadir/absen tetap dibawa sebagai keterangan tabel, bukan sebagai sumbu utama.
    """
    if "Skor_Atensi_Khusus" in df_cluster.columns and "Skor_Risiko_Presensi_Normalized" in df_cluster.columns:
        x = pd.to_numeric(df_cluster["Skor_Atensi_Khusus"], errors="coerce").fillna(0.0)
        y = pd.to_numeric(df_cluster["Skor_Risiko_Presensi_Normalized"], errors="coerce").fillna(0.0)
    elif "Skor_Risiko_Presensi" in df_cluster.columns:
        # Fallback untuk database lama.
        x = pd.to_numeric(df_cluster.get("Skor_Atensi_Khusus", 0), errors="coerce").fillna(0.0)
        y_raw = pd.to_numeric(df_cluster["Skor_Risiko_Presensi"], errors="coerce").fillna(0.0)
        y = (y_raw - y_raw.min()) / (y_raw.max() - y_raw.min()) if float(y_raw.max() - y_raw.min()) > 1e-12 else y_raw * 0
    else:
        raise ValueError("Kolom atribut K-Means untuk scatter tidak ditemukan.")

    df_plot = pd.DataFrame({
        "Name": df_cluster["Name"].astype(str) if "Name" in df_cluster.columns else [f"Data {i+1}" for i in range(len(df_cluster))],
        "Cluster": df_cluster["Cluster"].astype(int),
        "Skor_Atensi_Khusus": x,
        "Skor_Risiko_Presensi_Normalized": y,
        "Global_Rata_Hadir": pd.to_numeric(df_cluster.get("Global_Rata_Hadir", 0), errors="coerce").fillna(0.0),
        "Global_Rata_Absen": pd.to_numeric(df_cluster.get("Global_Rata_Absen", 0), errors="coerce").fillna(0.0),
    }).reset_index(drop=True)

    # Nomor titik diurutkan dari risiko tertinggi agar titik ekstrem mudah ditemukan.
    df_plot = df_plot.sort_values(["Skor_Risiko_Presensi_Normalized", "Skor_Atensi_Khusus"], ascending=[False, False]).reset_index(drop=True)
    df_plot["No"] = np.arange(1, len(df_plot) + 1)

    # Titik data tidak diberi jitter agar posisi scatter sama dengan nilai atribut K-Means.
    # Pergeseran kecil hanya diterapkan pada label nomor titik supaya label tidak menumpuk.
    label_offsets = [(0.014, 0.014), (-0.014, 0.014), (0.014, -0.014), (-0.014, -0.014), (0.0, 0.022)]

    ax.clear()
    for cl in sorted(df_plot["Cluster"].unique()):
        sub = df_plot[df_plot["Cluster"] == cl].copy()
        sc = ax.scatter(
            sub["Skor_Atensi_Khusus"], sub["Skor_Risiko_Presensi_Normalized"],
            s=185, alpha=0.96,
            edgecolors="#0f172a", linewidths=0.8,
            label=f"Cluster {cl}", picker=True, zorder=3
        )
        sc._df_sub = sub.reset_index(drop=True)

        ax.scatter(sub["Skor_Atensi_Khusus"].mean(), sub["Skor_Risiko_Presensi_Normalized"].mean(), s=170, marker="X", color="#111827", zorder=5)

        for idx, (_, r) in enumerate(sub.iterrows()):
            dx, dy = label_offsets[idx % len(label_offsets)]
            ax.text(
                r["Skor_Atensi_Khusus"] + dx,
                r["Skor_Risiko_Presensi_Normalized"] + dy,
                str(int(r["No"])),
                fontsize=8, fontweight="bold", color="#111827",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.10", fc="#ffffff", ec="#64748b", alpha=0.72)
            )

    metrics = getattr(df_cluster, "attrs", {}).get("metrics", {}) or {}
    k_best = metrics.get("best_k")
    sil = metrics.get("silhouette")

    title = "Scatter Cluster Berdasarkan Atribut K-Means"
    if k_best is not None:
        title += f" | K={k_best}"
    if sil is not None:
        title += f" | Silhouette={float(sil):.4f}"

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Skor Atensi Khusus (0-1)")
    ax.set_ylabel("Skor Risiko Presensi (0-1)")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10)
    ax.margins(x=0.08, y=0.12)

    if on_render_callback:
        on_render_callback(df_plot)

    def on_pick(event):
        artist = event.artist
        if hasattr(artist, "_df_sub"):
            ind = event.ind[0]
            row = artist._df_sub.iloc[ind]
            if on_click_callback:
                on_click_callback(row)

    ax.figure.canvas.mpl_connect("pick_event", on_pick)



def plot_silhouette_cluster_bars(X, labels, ax, title_prefix="Silhouette Plot"):
    """Plot silhouette standar dengan garis rata-rata total yang mudah dibaca.

    Garis putus-putus merah = rata-rata silhouette seluruh data.
    Blok cluster memakai nilai silhouette asli dari setiap anggota, bukan nilai buatan.
    """
    ax.clear()

    if X is None or labels is None:
        ax.text(0.5, 0.5, "Data silhouette tidak tersedia", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    Xv = X.values if hasattr(X, "values") else np.asarray(X)
    labels = np.asarray(labels).reshape(-1)

    if len(Xv) != len(labels):
        ax.text(0.5, 0.5, "Panjang X dan labels tidak sama", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    uniq = np.unique(labels)
    if len(uniq) < 2:
        ax.text(0.5, 0.5, "Silhouette butuh >= 2 cluster", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return

    sil_vals = silhouette_samples(Xv, labels)
    sil_avg = float(np.mean(sil_vals))

    y_lower = 10
    y_ticks = []
    y_labels = []

    for cl in sorted(uniq):
        cl_vals = np.sort(sil_vals[labels == cl])
        size_cl = int(cl_vals.shape[0])
        if size_cl == 0:
            continue

        y_upper = y_lower + size_cl
        y_range = np.arange(y_lower, y_upper)
        ax.fill_betweenx(y_range, 0, cl_vals, alpha=0.85)

        cluster_mean = float(np.mean(cl_vals))
        cluster_max = float(np.max(cl_vals))
        cluster_min = float(np.min(cl_vals))
        ax.vlines(cluster_mean, y_lower, y_upper, linestyles=":", linewidth=1.2, alpha=0.75)
        y_ticks.append(y_lower + 0.5 * size_cl)
        y_labels.append(f"C{int(cl)} | n={size_cl} | mean={cluster_mean:.3f}")

        ax.text(
            -0.04, y_lower + 0.5 * size_cl,
            f"min={cluster_min:.3f}\nmax={cluster_max:.3f}",
            va="center", ha="right", fontsize=8
        )
        y_lower = y_upper + 10

    ax.axvline(x=sil_avg, color="red", linestyle="--", linewidth=1.6, alpha=0.95, label=f"Rata-rata total = {sil_avg:.3f}")
    ax.set_title(f"{title_prefix} (avg total={sil_avg:.3f})")
    ax.set_xlabel("Silhouette Value")
    ax.set_ylabel("Cluster")
    ax.set_xlim([-0.2, 1.0])
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
