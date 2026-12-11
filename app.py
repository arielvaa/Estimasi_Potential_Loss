import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
DAY_MAP = {
    0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis",
    4: "Jumat", 5: "Sabtu", 6: "Minggu"
}
DOW_ORDER = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

DARK_BG = "#090d16"
CARD_BG = "#111827"
PLOT_BG = "#0d1322"
GRID_COLOR = "#1e293b"
TEXT_COLOR = "#f8fafc"
MUTED_TEXT = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_AMBER = "#f59e0b"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#fb7185"
ACCENT_PURPLE = "#a78bfa"
ACCENT_CYAN = "#2dd4bf"


def format_rupiah(val: float) -> str:
    if val is None or np.isnan(val):
        return "-"
    sign = "-" if val < 0 else ""
    return f"{sign}Rp {abs(val):,.0f}".replace(",", ".")


def apply_dark_layout(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(color=TEXT_COLOR, size=15),
            x=0.5,
            xanchor="center",
            y=0.96,
            yanchor="top"
        ),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=TEXT_COLOR, size=12),
        height=height,
        margin=dict(l=65, r=30, t=82, b=95),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(13, 19, 34, 0.9)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_COLOR, size=11)
        )
    )
    fig.update_xaxes(
        showgrid=True, gridcolor=GRID_COLOR, zeroline=False,
        linecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT), title_font=dict(color=TEXT_COLOR)
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=GRID_COLOR, zeroline=False,
        linecolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT), title_font=dict(color=TEXT_COLOR)
    )
    return fig


def load_and_validate_data(csv_name: str = "datanih.csv") -> tuple[pd.DataFrame, dict]:
    candidates = [
        Path(csv_name),
        Path("/content") / csv_name,
        Path(__file__).resolve().parent / csv_name if "__file__" in globals() else Path(csv_name),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(f"File '{csv_name}' tidak ditemukan di folder yang sama.")

    required_cols = [
        "Tanggal",
        "Hari",
        "Jumlah_Kendaraan_Pengunjung_Parkir",
        "Jumlah_Kendaraan_Bayar_Pajak",
        "Total_Pendapatan_Samsat",
    ]
    raw = pd.read_csv(data_path)
    missing_cols = sorted(set(required_cols) - set(raw.columns))
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}")

    df = raw[required_cols].copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    num_cols = [
        "Jumlah_Kendaraan_Pengunjung_Parkir",
        "Jumlah_Kendaraan_Bayar_Pajak",
        "Total_Pendapatan_Samsat",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required_cols).sort_values("Tanggal").reset_index(drop=True)
    if df["Tanggal"].duplicated().any():
        raise ValueError("Terdapat tanggal duplikat pada dataset.")

    expected_days = pd.date_range(df["Tanggal"].min(), df["Tanggal"].max(), freq="D")
    missing_dates = [str(d.date()) for d in expected_days.difference(pd.DatetimeIndex(df["Tanggal"]))]

    df["Hari_kalender"] = df["Tanggal"].dt.dayofweek.map(DAY_MAP)
    mismatches = int((~df["Hari"].astype(str).str.strip().str.title().eq(df["Hari_kalender"])).sum())

    df["is_closed"] = df["Total_Pendapatan_Samsat"].eq(0) & df["Jumlah_Kendaraan_Bayar_Pajak"].eq(0)
    df["status_layanan"] = np.where(df["is_closed"], "Tutup (Structural Zero)", "Operasional Aktif")
    df["dayofweek"] = df["Tanggal"].dt.dayofweek
    df["day_of_year"] = df["Tanggal"].dt.dayofyear

    active_mask = ~df["is_closed"]
    df["tarif_efektif"] = np.where(
        active_mask & (df["Jumlah_Kendaraan_Bayar_Pajak"] > 0),
        df["Total_Pendapatan_Samsat"] / df["Jumlah_Kendaraan_Bayar_Pajak"].replace(0, np.nan),
        np.nan
    )
    df["rasio_bayar_parkir"] = np.where(
        active_mask & (df["Jumlah_Kendaraan_Pengunjung_Parkir"] > 0),
        df["Jumlah_Kendaraan_Bayar_Pajak"] / df["Jumlah_Kendaraan_Pengunjung_Parkir"].replace(0, np.nan),
        np.nan
    )

    eda_summary = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "start_date": str(df["Tanggal"].min().date()),
        "end_date": str(df["Tanggal"].max().date()),
        "missing_values": int(raw[required_cols].isna().sum().sum()),
        "duplicate_dates": int(raw["Tanggal"].duplicated().sum()),
        "negative_values": int((df[num_cols] < 0).sum().sum()),
        "missing_calendar_dates": len(missing_dates),
        "day_label_mismatches": mismatches,
        "active_days": int(active_mask.sum()),
        "closed_days": int(df["is_closed"].sum()),
        "total_rev_active": float(df.loc[active_mask, "Total_Pendapatan_Samsat"].sum()),
        "mean_rev_active": float(df.loc[active_mask, "Total_Pendapatan_Samsat"].mean()),
        "median_rev_active": float(df.loc[active_mask, "Total_Pendapatan_Samsat"].median()),
        "mean_paid_active": float(df.loc[active_mask, "Jumlah_Kendaraan_Bayar_Pajak"].mean()),
        "mean_parkir_all": float(df["Jumlah_Kendaraan_Pengunjung_Parkir"].mean()),
        "mean_parkir_active": float(df.loc[active_mask, "Jumlah_Kendaraan_Pengunjung_Parkir"].mean()),
        "mean_parkir_closed": float(df.loc[df["is_closed"], "Jumlah_Kendaraan_Pengunjung_Parkir"].mean()),
        "mean_tarif_efektif": float(df["tarif_efektif"].mean()),
        "mean_rasio_bayar": float(df["rasio_bayar_parkir"].mean()),
    }
    return df, eda_summary


def build_features(dates: pd.Series, parkir: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dates)
    dow = dt.dt.dayofweek.astype(float)
    doy = dt.dt.dayofyear.astype(float)
    parkir_num = pd.to_numeric(parkir, errors="coerce").astype(float)

    feat = pd.DataFrame(index=dt.index)
    feat["parkir"] = parkir_num
    feat["log_parkir"] = np.log1p(np.clip(parkir_num, a_min=0, a_max=None))
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feat["is_saturday"] = (dow == 5).astype(float)
    feat["is_sunday"] = (dow == 6).astype(float)
    feat["is_weekday"] = (dow <= 4).astype(float)
    return feat


def make_model_pipeline(model_type: str) -> Pipeline:
    num_features = [
        "parkir", "log_parkir",
        "dow_sin", "dow_cos",
        "doy_sin", "doy_cos",
        "is_saturday", "is_sunday", "is_weekday"
    ]
    pre = ColumnTransformer(
        transformers=[("num", StandardScaler(), num_features)],
        remainder="drop"
    )
    if model_type == "ridge":
        reg = Ridge(alpha=15.0, random_state=RANDOM_STATE)
    elif model_type == "rf":
        reg = RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=4,
            random_state=RANDOM_STATE
        )
    else:
        raise ValueError("Tipe model tidak dikenal.")

    return Pipeline([("pre", pre), ("reg", reg)])


def train_and_evaluate(df: pd.DataFrame) -> dict:
    active_df = df.loc[~df["is_closed"]].sort_values("Tanggal").reset_index(drop=True)
    X_all = build_features(active_df["Tanggal"], active_df["Jumlah_Kendaraan_Pengunjung_Parkir"])
    y_all = active_df["Total_Pendapatan_Samsat"].astype(float).values

    n = len(active_df)
    idx_val_end = int(n * 0.85)

    X_te, y_te = X_all.iloc[idx_val_end:], y_all[idx_val_end:]
    dates_te = active_df["Tanggal"].iloc[idx_val_end:]

    X_tv = X_all.iloc[:idx_val_end]
    y_tv = y_all[:idx_val_end]
    n_splits = min(5, max(2, len(X_tv) // 10))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    results = {}
    for m_key, m_label in [("ridge", "Ridge Regression"), ("rf", "Random Forest Regressor")]:
        cv_residuals = []
        for tr_i, val_i in tscv.split(X_tv):
            fold_pipe = make_model_pipeline(m_key)
            fold_pipe.fit(X_tv.iloc[tr_i], y_tv[tr_i])
            preds = fold_pipe.predict(X_tv.iloc[val_i])
            cv_residuals.extend(y_tv[val_i] - preds)

        cv_residuals = np.array(cv_residuals, dtype=float)
        q95_abs = float(np.percentile(np.abs(cv_residuals), 95)) if len(cv_residuals) > 0 else float(np.std(y_tv) * 0.5)
        ci_half_width = max(q95_abs, float(np.std(y_all) * 0.15))

        full_pipe = make_model_pipeline(m_key)
        full_pipe.fit(X_all, y_all)

        holdout_pipe = make_model_pipeline(m_key)
        holdout_pipe.fit(X_tv, y_tv)
        y_te_pred = holdout_pipe.predict(X_te)

        results[m_key] = {
            "label": m_label,
            "full_pipe": full_pipe,
            "ci_half_width": ci_half_width,
            "cv_mae": float(np.mean(np.abs(cv_residuals))),
            "test_mae": float(mean_absolute_error(y_te, y_te_pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_te, y_te_pred))),
            "test_r2": float(r2_score(y_te, y_te_pred)),
            "test_dates": dates_te,
            "test_actual": y_te,
            "test_pred": y_te_pred,
        }

    return results


DF, EDA = load_and_validate_data("datanih.csv")
MODELS = train_and_evaluate(DF)
ACTIVE_DF = DF.loc[~DF["is_closed"]].copy()
CLOSED_DF = DF.loc[DF["is_closed"]].copy()


def build_eda_table() -> pd.DataFrame:
    return pd.DataFrame([
        {"Indikator": "Rentang & Dimensi Data", "Nilai": f"{EDA['rows']} baris × {EDA['cols']} kolom ({EDA['start_date']} s.d. {EDA['end_date']})"},
        {"Indikator": "Integritas Data", "Nilai": f"Missing: {EDA['missing_values']} | Duplikat: {EDA['duplicate_dates']} | Negatif: {EDA['negative_values']} | Mismatch Hari: {EDA['day_label_mismatches']} | Bolong: {EDA['missing_calendar_dates']}"},
        {"Indikator": "Hari Operasional vs Tutup", "Nilai": f"{EDA['active_days']} hari aktif | {EDA['closed_days']} hari tutup (structural zero)"},
        {"Indikator": "Pendapatan Hari Aktif", "Nilai": f"Total: {format_rupiah(EDA['total_rev_active'])} | Rata-rata: {format_rupiah(EDA['mean_rev_active'])} | Median: {format_rupiah(EDA['median_rev_active'])}"},
        {"Indikator": "Kendaraan Pengunjung Parkir", "Nilai": f"Semua hari: {EDA['mean_parkir_all']:,.0f} | Hari aktif: {EDA['mean_parkir_active']:,.0f} | Hari tutup: {EDA['mean_parkir_closed']:,.0f}"},
    ])


def make_eda_and_test_plots():
    fig_eda = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Rata-Rata Parkir per Status", "Rata-Rata Pendapatan per Hari")
    )
    status_parkir = DF.groupby("status_layanan", as_index=False)["Jumlah_Kendaraan_Pengunjung_Parkir"].mean()
    fig_eda.add_trace(go.Bar(
        x=status_parkir["status_layanan"],
        y=status_parkir["Jumlah_Kendaraan_Pengunjung_Parkir"],
        name="Rata-Rata Parkir",
        marker_color=[ACCENT_BLUE, ACCENT_RED],
        hovertemplate="<b>%{x}</b><br>Parkir: %{y:,.0f}<extra></extra>"
    ), row=1, col=1)

    dow_stats = (
        ACTIVE_DF.groupby("Hari", as_index=False)["Total_Pendapatan_Samsat"]
        .mean()
        .set_index("Hari")
        .reindex(DOW_ORDER)
        .reset_index()
    )
    fig_eda.add_trace(go.Bar(
        x=dow_stats["Hari"],
        y=dow_stats["Total_Pendapatan_Samsat"],
        name="Rata-Rata Pendapatan Aktif",
        marker_color=ACCENT_PURPLE,
        hovertemplate="<b>%{x}</b><br>Pendapatan: Rp %{y:,.0f}<extra></extra>"
    ), row=1, col=2)

    apply_dark_layout(fig_eda, "Eksplorasi Data", height=440)
    for ann in fig_eda.layout.annotations:
        ann.update(font=dict(color=TEXT_COLOR, size=12), y=1.06, xanchor="center")
    fig_eda.update_yaxes(title_text="Kendaraan", row=1, col=1)
    fig_eda.update_yaxes(title_text="Pendapatan (Rp)", row=1, col=2)

    fig_te = go.Figure()
    for m_key, color, dash in [("ridge", ACCENT_BLUE, "solid"), ("rf", ACCENT_AMBER, "dash")]:
        res = MODELS[m_key]
        fig_te.add_trace(go.Scatter(
            x=res["test_dates"],
            y=res["test_pred"],
            mode="lines+markers",
            name=f"{res['label']} (MAE: {format_rupiah(res['test_mae'])})",
            line=dict(color=color, width=2.2, dash=dash),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>" + res["label"] + ": Rp %{y:,.0f}<extra></extra>"
        ))
    first_res = MODELS["ridge"]
    fig_te.add_trace(go.Scatter(
        x=first_res["test_dates"],
        y=first_res["test_actual"],
        mode="lines+markers",
        name="Aktual Test",
        line=dict(color=ACCENT_GREEN, width=2.5),
        marker=dict(size=7),
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>"
    ))
    apply_dark_layout(fig_te, "Evaluasi 15% Data Test", height=440)
    fig_te.update_xaxes(title_text="Tanggal")
    fig_te.update_yaxes(title_text="Pendapatan (Rp)")

    metrics_df = pd.DataFrame([
        {
            "Model": MODELS["ridge"]["label"],
            "CV MAE": format_rupiah(MODELS["ridge"]["cv_mae"]),
            "Test MAE": format_rupiah(MODELS["ridge"]["test_mae"]),
            "Test RMSE": format_rupiah(MODELS["ridge"]["test_rmse"]),
            "Test R²": f"{MODELS['ridge']['test_r2']:.3f}",
            "± CI 95%": format_rupiah(MODELS["ridge"]["ci_half_width"]),
        },
        {
            "Model": MODELS["rf"]["label"],
            "CV MAE": format_rupiah(MODELS["rf"]["cv_mae"]),
            "Test MAE": format_rupiah(MODELS["rf"]["test_mae"]),
            "Test RMSE": format_rupiah(MODELS["rf"]["test_rmse"]),
            "Test R²": f"{MODELS['rf']['test_r2']:.3f}",
            "± CI 95%": format_rupiah(MODELS["rf"]["ci_half_width"]),
        },
    ])
    return fig_eda, fig_te, metrics_df


def get_default_parkir_for_date(target_date_str: str) -> tuple[int, str]:
    dt = pd.to_datetime(target_date_str, errors="coerce")
    if pd.isna(dt):
        dt = DF["Tanggal"].max()

    match = DF.loc[DF["Tanggal"].dt.date == dt.date()]
    if not match.empty:
        row = match.iloc[0]
        parkir_val = int(row["Jumlah_Kendaraan_Pengunjung_Parkir"])
        info = (
            f"**{dt.strftime('%Y-%m-%d')} ({DAY_MAP[dt.dayofweek]})** — {row['status_layanan']} | "
            f"Parkir: **{parkir_val:,}** | Aktual: **{format_rupiah(row['Total_Pendapatan_Samsat'])}**."
        )
        return parkir_val, info

    same_dow = DF.loc[DF["dayofweek"] == dt.dayofweek, "Jumlah_Kendaraan_Pengunjung_Parkir"]
    fallback = int(round(same_dow.mean())) if not same_dow.empty else int(round(EDA["mean_parkir_all"]))
    info = (
        f"**{dt.strftime('%Y-%m-%d')} ({DAY_MAP[dt.dayofweek]})** di luar rentang data historis. "
        f"Parkir otomatis dari rata-rata {DAY_MAP[dt.dayofweek]}: **{fallback:,}** kendaraan."
    )
    return fallback, info


def make_prediction_plot(
    target_date_str: str,
    parkir_input: float,
    model_choice: str,
    show_both_models: bool,
):
    dt = pd.to_datetime(target_date_str, errors="coerce")
    if pd.isna(dt):
        dt = DF["Tanggal"].max()
    dow_idx = int(dt.dayofweek)
    hari_nama = DAY_MAP[dow_idx]
    parkir_val = float(max(0.0, parkir_input if parkir_input is not None else 0.0))

    feat_input = build_features(pd.Series([dt]), pd.Series([parkir_val]))

    m_key = "rf" if "Random Forest" in model_choice else "ridge"
    other_key = "ridge" if m_key == "rf" else "rf"

    pred_main = float(np.clip(MODELS[m_key]["full_pipe"].predict(feat_input)[0], 0.0, None))
    ci_main = MODELS[m_key]["ci_half_width"]
    low_main = float(max(0.0, pred_main - ci_main))
    high_main = float(pred_main + ci_main)

    pred_other = float(np.clip(MODELS[other_key]["full_pipe"].predict(feat_input)[0], 0.0, None))
    ci_other = MODELS[other_key]["ci_half_width"]
    low_other = float(max(0.0, pred_other - ci_other))
    high_other = float(pred_other + ci_other)

    avg_all_active = float(ACTIVE_DF["Total_Pendapatan_Samsat"].mean())
    same_day_active = ACTIVE_DF.loc[ACTIVE_DF["dayofweek"] == dow_idx, "Total_Pendapatan_Samsat"]
    avg_same_day = float(same_day_active.mean()) if not same_day_active.empty else avg_all_active
    n_same_day = int(len(same_day_active))

    diff_vs_all = pred_main - avg_all_active
    pct_vs_all = (diff_vs_all / avg_all_active * 100.0) if avg_all_active > 0 else 0.0
    diff_vs_day = pred_main - avg_same_day

    in_hist = DF.loc[DF["Tanggal"].dt.date == dt.date()]
    if not in_hist.empty:
        r0 = in_hist.iloc[0]
        actual_txt = f"{format_rupiah(r0['Total_Pendapatan_Samsat'])} ({r0['status_layanan']})"
    else:
        actual_txt = "tidak ada pembanding data aktual pada tanggal ini"

    note_md = ""
    if dow_idx == 6:
        note_md = "> **Catatan:** Hari Minggu tutup struktural; prediksi merupakan ekstrapolasi fitur kalender & parkir."
    elif not in_hist.empty and bool(in_hist.iloc[0]["is_closed"]):
        note_md = "> **Catatan:** Hari tutup/libur; prediksi menggambarkan estimasi *potential loss* jika beroperasi."

    kpi_df = pd.DataFrame([
        {
            "Indikator": f"Prediksi ({MODELS[m_key]['label']})",
            "Nilai": format_rupiah(pred_main),
            "Keterangan": f"Parkir: {parkir_val:,.0f} kendaraan",
        },
        {
            "Indikator": "Confidence Interval (95%)",
            "Nilai": f"{format_rupiah(low_main)} – {format_rupiah(high_main)}",
            "Keterangan": f"Margin: ± {format_rupiah(ci_main)}",
        },
        {
            "Indikator": f"Pembanding ({MODELS[other_key]['label']})",
            "Nilai": format_rupiah(pred_other),
            "Keterangan": f"CI 95%: {format_rupiah(low_other)} – {format_rupiah(high_other)}",
        },
        {
            "Indikator": "Rata-Rata Pengamatan (Hari Aktif)",
            "Nilai": format_rupiah(avg_all_active),
            "Keterangan": f"Selisih: {format_rupiah(diff_vs_all)} ({pct_vs_all:+.1f}%)",
        },
        {
            "Indikator": f"Rata-Rata Hari {hari_nama} Aktif",
            "Nilai": format_rupiah(avg_same_day),
            "Keterangan": f"{n_same_day} hari {hari_nama} aktif | Selisih: {format_rupiah(diff_vs_day)}",
        },
        {
            "Indikator": "Pendapatan Aktual Data",
            "Nilai": actual_txt,
            "Keterangan": "Dilatih hanya pada hari aktif",
        },
    ])

    kpi_header = f"### Hasil Prediksi — {dt.strftime('%Y-%m-%d')} ({hari_nama})"
    if note_md:
        kpi_header = f"{kpi_header}\n{note_md}"

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=ACTIVE_DF["Tanggal"],
        y=ACTIVE_DF["Total_Pendapatan_Samsat"],
        mode="lines+markers",
        name="Aktual (Hari Aktif)",
        line=dict(color=ACCENT_BLUE, width=2.2),
        marker=dict(size=6, color=ACCENT_BLUE),
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>"
    ))
    fig_ts.add_trace(go.Scatter(
        x=CLOSED_DF["Tanggal"],
        y=CLOSED_DF["Total_Pendapatan_Samsat"],
        mode="markers",
        name="Hari Tutup (Rp 0)",
        marker=dict(color=ACCENT_RED, size=8, symbol="x"),
        customdata=np.stack([CLOSED_DF["Hari"], CLOSED_DF["Jumlah_Kendaraan_Pengunjung_Parkir"]], axis=-1),
        hovertemplate="<b>%{x|%Y-%m-%d} (%{customdata[0]})</b><br>Tutup<br>Parkir: %{customdata[1]:,.0f}<extra></extra>"
    ))
    fig_ts.add_hline(
        y=avg_all_active, line_dash="dash", line_color=ACCENT_GREEN,
        annotation_text=f"Rata-Rata Aktif: {format_rupiah(avg_all_active)}",
        annotation_position="top left", annotation_font_color=ACCENT_GREEN
    )
    if n_same_day > 0:
        fig_ts.add_hline(
            y=avg_same_day, line_dash="dot", line_color=ACCENT_PURPLE,
            annotation_text=f"Rata-Rata {hari_nama}: {format_rupiah(avg_same_day)}",
            annotation_position="bottom left", annotation_font_color=ACCENT_PURPLE
        )
    fig_ts.add_trace(go.Scatter(
        x=[dt], y=[pred_main], mode="markers",
        name=f"Prediksi {MODELS[m_key]['label']}",
        marker=dict(color=ACCENT_AMBER, size=15, symbol="diamond", line=dict(color="#ffffff", width=1.5)),
        error_y=dict(
            type="data", symmetric=False,
            array=[high_main - pred_main], arrayminus=[pred_main - low_main],
            color=ACCENT_AMBER, thickness=2.5, width=8
        ),
        hovertemplate=(
            f"<b>{MODELS[m_key]['label']}</b><br>%{{x|%Y-%m-%d}} ({hari_nama})<br>"
            f"Prediksi: {format_rupiah(pred_main)}<br>CI 95%: {format_rupiah(low_main)} – {format_rupiah(high_main)}<extra></extra>"
        )
    ))
    if show_both_models:
        fig_ts.add_trace(go.Scatter(
            x=[dt], y=[pred_other], mode="markers",
            name=f"Prediksi {MODELS[other_key]['label']}",
            marker=dict(color=ACCENT_CYAN, size=13, symbol="star", line=dict(color="#ffffff", width=1.2)),
            error_y=dict(
                type="data", symmetric=False,
                array=[high_other - pred_other], arrayminus=[pred_other - low_other],
                color=ACCENT_CYAN, thickness=2, width=6
            ),
            hovertemplate=(
                f"<b>{MODELS[other_key]['label']}</b><br>%{{x|%Y-%m-%d}} ({hari_nama})<br>"
                f"Prediksi: {format_rupiah(pred_other)}<br>CI 95%: {format_rupiah(low_other)} – {format_rupiah(high_other)}<extra></extra>"
            )
        ))

    apply_dark_layout(fig_ts, "Historis, Rata-Rata Pengamatan & Prediksi Tanggal Target (CI 95%)", height=460)
    fig_ts.update_xaxes(title_text="Tanggal")
    fig_ts.update_yaxes(title_text="Pendapatan (Rp)")

    return kpi_header, kpi_df, fig_ts


DARK_CSS = f"""
:root, html, body, .gradio-container, .gradio-container * {{
    color-scheme: dark !important;
}}
html, body, .gradio-container {{
    background-color: {DARK_BG} !important;
    color: {TEXT_COLOR} !important;
}}
.header-center {{
    text-align: center !important;
    margin: 0 auto 16px auto !important;
    padding: 18px 20px !important;
    background: {CARD_BG} !important;
    border: 1px solid {GRID_COLOR} !important;
    border-radius: 12px !important;
}}
.header-center h1, .header-center p {{
    text-align: center !important;
    margin-left: auto !important;
    margin-right: auto !important;
}}
.header-center p {{
    color: {MUTED_TEXT} !important;
    max-width: 900px;
}}
.gr-box, .gr-panel, .gr-form, .gr-group, .block, .form, [class*="panel"], [class*="box"] {{
    background-color: {CARD_BG} !important;
    border-color: {GRID_COLOR} !important;
    color: {TEXT_COLOR} !important;
}}
input, textarea, select, .gr-input, .gr-text-input, .gr-number input,
input[type="text"], input[type="number"], input[type="date"] {{
    background-color: {PLOT_BG} !important;
    color: {TEXT_COLOR} !important;
    border: 1px solid {GRID_COLOR} !important;
}}
label, span, .prose, .markdown-text, h1, h2, h3, h4, p, li {{
    color: {TEXT_COLOR} !important;
}}
button, .gr-button, button.secondary {{
    background-color: #1e293b !important;
    color: {TEXT_COLOR} !important;
    border: 1px solid #334155 !important;
}}
button:hover, .gr-button:hover {{
    background-color: #334155 !important;
}}
button.primary, .gr-button-primary {{
    background: linear-gradient(135deg, #f59e0b, #d97706) !important;
    color: #090d16 !important;
    border: none !important;
    font-weight: 700 !important;
}}
button.primary *, .gr-button-primary * {{
    color: #090d16 !important;
}}
/* Semua header tabel & nilai cell rata tengah */
.gr-dataframe, .table-wrap, table, thead, tbody, tr, th, td,
[data-testid="dataframe"], [data-testid="dataframe"] > div,
[data-testid="dataframe"] table, [data-testid="dataframe"] thead, [data-testid="dataframe"] tbody,
[data-testid="dataframe"] tr, [data-testid="dataframe"] th, [data-testid="dataframe"] td {{
    background-color: {PLOT_BG} !important;
    color: {TEXT_COLOR} !important;
    border-color: {GRID_COLOR} !important;
    text-align: center !important;
}}
th, [data-testid="dataframe"] th, [data-testid="dataframe"] th > div, [data-testid="dataframe"] th * {{
    background-color: #172033 !important;
    color: {TEXT_COLOR} !important;
    text-align: center !important;
    justify-content: center !important;
    align-items: center !important;
}}
td, [data-testid="dataframe"] td, [data-testid="dataframe"] td > div, [data-testid="dataframe"] td * {{
    background-color: {PLOT_BG} !important;
    color: {TEXT_COLOR} !important;
    text-align: center !important;
    justify-content: center !important;
    align-items: center !important;
}}
[data-testid="dataframe"] tr:nth-child(even) td,
[data-testid="dataframe"] tr:nth-child(even) td > div,
[data-testid="dataframe"] tr:nth-child(even) td * {{
    background-color: #131c2e !important;
}}
[data-testid="dataframe"] tr:hover td,
[data-testid="dataframe"] tr:hover td > div,
[data-testid="dataframe"] tr:hover td * {{
    background-color: #1e293b !important;
}}
input[type="radio"], input[type="checkbox"] {{
    accent-color: {ACCENT_AMBER} !important;
}}
"""


def create_app() -> gr.Blocks:
    default_closed = CLOSED_DF["Tanggal"].iloc[0].strftime("%Y-%m-%d") if len(CLOSED_DF) > 0 else EDA["end_date"]
    init_parkir, _ = get_default_parkir_for_date(default_closed)
    init_kpi_header, init_kpi_df, init_fig_ts = make_prediction_plot(
        default_closed, init_parkir, "Random Forest Regressor", True
    )
    fig_eda, fig_te, eval_table = make_eda_and_test_plots()
    eda_table = build_eda_table()

    preview_df = DF[[
        "Tanggal", "Hari", "status_layanan",
        "Jumlah_Kendaraan_Pengunjung_Parkir",
        "Jumlah_Kendaraan_Bayar_Pajak",
        "Total_Pendapatan_Samsat"
    ]].copy()
    preview_df["Tanggal"] = preview_df["Tanggal"].dt.strftime("%Y-%m-%d")

    theme = gr.themes.Base(primary_hue="amber", secondary_hue="sky", neutral_hue="slate").set(
        body_background_fill=DARK_BG,
        body_background_fill_dark=DARK_BG,
        body_text_color=TEXT_COLOR,
        body_text_color_dark=TEXT_COLOR,
        block_background_fill=CARD_BG,
        block_background_fill_dark=CARD_BG,
        block_border_color=GRID_COLOR,
        block_border_color_dark=GRID_COLOR,
        block_label_background_fill=CARD_BG,
        block_label_background_fill_dark=CARD_BG,
        block_label_text_color=TEXT_COLOR,
        block_label_text_color_dark=TEXT_COLOR,
        input_background_fill=PLOT_BG,
        input_background_fill_dark=PLOT_BG,
        input_border_color=GRID_COLOR,
        input_border_color_dark=GRID_COLOR,
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_dark="#1e293b",
        button_secondary_text_color=TEXT_COLOR,
        button_secondary_text_color_dark=TEXT_COLOR,
        table_even_background_fill="#131c2e",
        table_even_background_fill_dark="#131c2e",
        table_odd_background_fill=PLOT_BG,
        table_odd_background_fill_dark=PLOT_BG,
    )

    with gr.Blocks(title="Data Samsat Ladies Mall Boemi Kedaton", theme=theme, css=DARK_CSS) as demo:
        gr.HTML(
            """
            <div class="header-center">
                <h1>Estimasi Potential Loss Pendapatan Samsat Ladies – Mall Boemi Kedaton</h1>
                <p>Eksplorasi data, evaluasi model, dan prediksi pendapatan/potential loss dengan CI 95%.</p>
            </div>
            """
        )

        with gr.Tab("EDA & Prediksi"):
            gr.Dataframe(value=preview_df, label="Data Samsat Ladies Mall Boemi Kedaton (90 Baris)", interactive=False)
            gr.Dataframe(value=eda_table, label="Ringkasan EDA", interactive=False)

            with gr.Row():
                gr.Plot(value=fig_eda)
                gr.Plot(value=fig_te)

            gr.Dataframe(value=eval_table, label="Evaluasi Model", interactive=False)

            gr.Markdown("---")
            gr.Markdown("## Prediksi Tanggal")
            with gr.Row():
                with gr.Column(scale=1):
                    date_input = gr.Textbox(
                        label="Tanggal",
                        value=default_closed,
                        elem_id="date_picker_input",
                        info="Klik kolom untuk memilih tanggal"
                    )
                    gr.HTML(
                        """
                        <script>
                        (function() {
                            function upgradeDateInput() {
                                const wrap = document.getElementById('date_picker_input');
                                if (!wrap) return;
                                const inp = wrap.querySelector('input');
                                if (!inp || inp.type === 'date') return;
                                inp.type = 'date';
                                inp.dispatchEvent(new Event('change', { bubbles: true }));
                            }
                            setInterval(upgradeDateInput, 500);
                        })();
                        </script>
                        """
                    )
                    parkir_input = gr.Number(
                        label="Jumlah Kendaraan Pengunjung Parkir",
                        value=init_parkir,
                        minimum=0,
                        step=50
                    )
                    model_choice = gr.Radio(
                        choices=["Random Forest Regressor", "Ridge Regression"],
                        value="Random Forest Regressor",
                        label="Model Utama"
                    )
                    show_both = gr.Checkbox(
                        label="Tampilkan pembanding model kedua",
                        value=True
                    )

                with gr.Column(scale=2):
                    kpi_header_md = gr.Markdown(init_kpi_header)
                    kpi_table_out = gr.Dataframe(
                        value=init_kpi_df,
                        label=f"Hasil Prediksi — {default_closed} ({DAY_MAP[pd.to_datetime(default_closed).dayofweek]})",
                        interactive=False
                    )

            plot_ts_out = gr.Plot(value=init_fig_ts)

        def on_date_change(d_str, m_choice, show_both_val):
            new_parkir, _ = get_default_parkir_for_date(d_str)
            kpi_h, kpi_df, fig_out = make_prediction_plot(d_str, new_parkir, m_choice, show_both_val)
            dt_clean = pd.to_datetime(d_str, errors="coerce")
            if pd.isna(dt_clean):
                dt_clean = DF["Tanggal"].max()
            tbl_label = f"Hasil Prediksi — {dt_clean.strftime('%Y-%m-%d')} ({DAY_MAP[dt_clean.dayofweek]})"
            return new_parkir, kpi_h, gr.Dataframe(value=kpi_df, label=tbl_label), fig_out

        def on_input_change(d_str, p_val, m_choice, show_both_val):
            kpi_h, kpi_df, fig_out = make_prediction_plot(d_str, p_val, m_choice, show_both_val)
            dt_clean = pd.to_datetime(d_str, errors="coerce")
            if pd.isna(dt_clean):
                dt_clean = DF["Tanggal"].max()
            tbl_label = f"Hasil Prediksi — {dt_clean.strftime('%Y-%m-%d')} ({DAY_MAP[dt_clean.dayofweek]})"
            return kpi_h, gr.Dataframe(value=kpi_df, label=tbl_label), fig_out

        date_input.change(
            fn=on_date_change,
            inputs=[date_input, model_choice, show_both],
            outputs=[parkir_input, kpi_header_md, kpi_table_out, plot_ts_out]
        )

        for comp in [parkir_input, model_choice, show_both]:
            comp.change(
                fn=on_input_change,
                inputs=[date_input, parkir_input, model_choice, show_both],
                outputs=[kpi_header_md, kpi_table_out, plot_ts_out]
            )

    return demo


import os

demo = create_app()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )