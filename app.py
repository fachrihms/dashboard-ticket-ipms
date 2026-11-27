import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Dashboard Monitoring Ticket IPMS", layout="wide")

# ---------- Helpers ----------

TEAM_ACN = ['Denmas Muhammad Ridwan', 'Prescy P. Arum']
TEAM_VIP = [
    'Ananda Agta Ramadan', 'Aqiilah Aulia Safitri', 'Bima Adi Nugraha',
    'Muhammad Faqih', 'Khuzainil Ardiansyah Syarif', 'Yunian Edwi Risnawaputra',
    'Dimas Fauzan Nurhidayat', 'Purwanto',
]
TEAM_MURNI = [
    'Fachri Hidayah Maliki Saddam', 'Adinda Kurnia Rifanti', 'Bagas Prasetio',
    'Gilang Rizky Ramadhan', 'Novi Dwi Mega Astuti', 'Maskharis',
    'Ramadhani Ari Putra', 'Alan Novariyanto', 'Afifah Nofa Kurnia Rahmadani',
    'Gradien Pratama', 'Yusup Maulana Hidayat',
]
TEAM_COLOR_MAP = {
    "ACN": "violet",
    "VIP": "navy",
    "IPMS": "skyblue",
    "PLN": "gray",
}


def get_team_group(user):
    """Map a 'Task Assign To' name to its team group (case/whitespace-insensitive)."""
    user_str = str(user).strip().lower()
    if user_str in [x.lower() for x in TEAM_ACN]:
        return "ACN"
    if user_str in [x.lower() for x in TEAM_VIP]:
        return "VIP"
    if user_str in [x.lower() for x in TEAM_MURNI]:
        return "IPMS"
    return "PLN"


SLA_STATUS_ORDER = [
    "Tidak Masuk Eskalasi",
    "Masuk Eskalasi 1",
    "Masuk Eskalasi 2",
    "Masuk Eskalasi 3",
    "Breach SLA",
    "On Hold (Waiting)",
]


def _ada_data(value):
    """True if the cell has a real value (not NaN/empty/'nan'/'nat'/'none'/'null')."""
    if pd.isna(value):
        return False
    value_str = str(value).strip().lower()
    return value_str not in ["", "nan", "nat", "none", "null"]


def _ada_data_lewat(value, today):
    """True if the cell has data AND, when that data parses as a date, the date
    is today or in the past (a future date is just a countdown target, not yet triggered)."""
    if not _ada_data(value):
        return False
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return parsed.date() <= today
    # Not a date-like value (e.g. plain text/flag) — count it as-is
    return True


def compute_sla_status(row, today=None):
    """Priority: Breach SLA > Eskalasi 3 > Eskalasi 2 > Eskalasi 1 > On Hold (Waiting) > Tidak Masuk Eskalasi.
    - Breached: text 'true' counts immediately; if the value is a date instead, it only
      counts as a breach when that date is today or earlier (future date = not yet breached).
    - Escalation 1/2/3: counts only if the cell has data AND (when date-like) the date is
      today or earlier — a future escalation date is just a countdown, not yet triggered.
    - On Hold (Waiting): Waiting > 0 AND Status is currently an active waiting status
      (avoids counting tickets that only *historically* waited but are now closed/resolved)
    """
    if today is None:
        today = pd.Timestamp.now().date()

    breached_raw = row.get("Breached")
    breached_clean = str(breached_raw).strip().lower()
    if breached_clean == "true":
        return "Breach SLA"
    if breached_clean not in ["true", "false", "", "nan", "nat", "none", "null"]:
        # Breached holds something else — likely a date; apply the same past/today rule
        if _ada_data_lewat(breached_raw, today):
            return "Breach SLA"
    if _ada_data_lewat(row.get("Escalation 3"), today):
        return "Masuk Eskalasi 3"
    if _ada_data_lewat(row.get("Escalation 2"), today):
        return "Masuk Eskalasi 2"
    if _ada_data_lewat(row.get("Escalation 1"), today):
        return "Masuk Eskalasi 1"
    waiting_clean = pd.to_numeric(row.get("Waiting"), errors="coerce")
    status_clean = str(row.get("Status", "")).strip().lower()
    is_active_waiting = status_clean in ["waiting for customer", "waiting for 3rd party"]
    if pd.notna(waiting_clean) and waiting_clean > 0 and is_active_waiting:
        return "On Hold (Waiting)"
    return "Tidak Masuk Eskalasi"


DATE_COLS = [
    "Ticket Created On", "Task Created On", "Task Assigned On",
    "Task Completed On", "Ticket Resolved On", "Ticket Modified On",
    "Ticket Closed On", "Accepted On",
    "Escalation 1", "Escalation 2", "Escalation 3",
]

# Seed dictionary for ticket category clustering (TF-IDF + cosine similarity)
SEED_DICT = {
    "dsa vinotek": [
        "dsa", "vinotek", "otp", "e-sign", "e materai", "sertifikat digital",
        "kode verifikasi", "otp gagal", "vinotek error"
    ],
    "user_management": [
        "user", "aktivasi", "pendaftaran", "akun", "gagal daftar",
        "username", "registrasi", "login"
    ],
    "po": [
        "po", "purchase order", "service item", "po tidak muncul",
        "mismatch po", "po hilang", "material", "gr", "service line",
        "termin", "singkron"
    ],
    "ba": [
        "ba", "berita acara", "bapp", "bapb", "bastp", "dokumen",
        "revisi", "materai", "tanda tangan"
    ],
    "anggaran": [
        "anggaran", "budget", "skko", "skki", "anggaran tidak ditemukan"
    ],
    "garansi": [
        "garansi", "jaminan", "bg", "bank garansi", "e-guarantee"
    ],
    "kontrak": [
        "kontrak", "kontrak tidak muncul", "kontrak belum", "relokasi kontrak"
    ],
    "lain_lain": [
        "general", "other", "lain"
    ]
}


@st.cache_data
def get_stopwords_id():
    import requests
    try:
        url = "https://raw.githubusercontent.com/stopwords-iso/stopwords-id/master/stopwords-id.txt"
        text = requests.get(url, timeout=10).text
        return [w.strip() for w in text.split("\n") if w.strip()]
    except Exception:
        return None  # fall back to no custom stopwords if offline


@st.cache_data(max_entries=1, show_spinner=False)
def categorize_tickets(descriptions: tuple):
    """Assign each description to a category using TF-IDF + cosine similarity
    against seed keyword sentences. Cached on the exact set of descriptions.

    Memory-light but result-identical to a full TfidfVectorizer(ngram_range=(1, 2))
    fit: only n-grams that can appear in the seed sentences matter for the argmax
    (the per-document L2 norm is a constant factor per row), so we count just those
    instead of building a vocabulary of millions of bigrams."""
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    texts = list(descriptions)
    stopwords_id = get_stopwords_id()

    seed_sentences = [" ".join(v) for v in SEED_DICT.values()]
    cluster_names = list(SEED_DICT.keys())

    analyzer = CountVectorizer(stop_words=stopwords_id, ngram_range=(1, 2)).build_analyzer()
    candidates = sorted({t for s in seed_sentences for t in analyzer(s)})

    cv = CountVectorizer(stop_words=stopwords_id, ngram_range=(1, 2), vocabulary=candidates, dtype=np.float64)
    X = cv.fit_transform(texts).tocsr()
    S = cv.transform(seed_sentences).tocsr()

    n_docs = X.shape[0]
    doc_freq = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1.0
    idf[doc_freq == 0] = 0.0  # term never seen in the corpus -> ignored, same as the full vectorizer

    X = X.multiply(idf).tocsr()
    S = S.multiply(idf).tocsr()
    seed_norms = np.sqrt(np.asarray(S.multiply(S).sum(axis=1)).ravel())
    seed_norms[seed_norms == 0] = 1.0
    S = S.multiply(1.0 / seed_norms[:, None]).tocsr()

    scores = (X @ S.T).toarray()
    return [cluster_names[idx] for idx in scores.argmax(axis=1)]


def load_one(file_bytes, file_name):
    df = pd.read_excel(file_bytes, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    for col in DATE_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df["Source File"] = file_name
    return df


@st.cache_data(max_entries=1, show_spinner="Membaca file Excel...")
def load_and_combine(files_data):
    """files_data: list of (name, bytes) tuples — bytes so caching works reliably."""
    import io
    frames = []
    for name, raw in files_data:
        frames.append(load_one(io.BytesIO(raw), name))
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined


def to_bool_series(s):
    """Normalize columns like Breached / SLA Passed / First Call Resolution
    which may come in as Yes/No, True/False, 1/0, etc."""
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["yes", "true", "1", "y"])


# ---------- Sidebar: upload ----------

st.sidebar.title("📥 Data")
uploaded_files = st.sidebar.file_uploader(
    "Upload Excel workbook (.xlsx) — bisa lebih dari 1 file",
    type=["xlsx", "xls"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.title("🎫 Dashboard Monitoring Ticket IPMS")
    st.info("Upload satu atau beberapa file Excel (.xlsx) di sidebar kiri untuk mulai. Kalau lebih dari satu file diupload, datanya otomatis digabung (misal data periode 1 + periode 2).")
    st.stop()

files_data = [(f.name, f.getvalue()) for f in uploaded_files]
df = load_and_combine(tuple(files_data))  # tuple so it's hashable for caching

if df.empty:
    st.warning("File terbaca tapi tidak ada baris data.")
    st.stop()

if len(uploaded_files) > 1:
    st.sidebar.success(f"{len(uploaded_files)} file digabung: " + ", ".join(f.name for f in uploaded_files))

# ---------- Category clustering (Description -> Cluster) ----------

if "Description" in df.columns:
    has_desc = df["Description"].notna()
    if has_desc.any():
        desc_texts = df.loc[has_desc, "Description"].astype(str).tolist()
        with st.spinner("Mengkategorikan jenis tiket..."):
            clusters = categorize_tickets(tuple(desc_texts))
        df["Cluster"] = pd.NA
        df.loc[has_desc, "Cluster"] = clusters

# ---------- Sidebar: filters ----------

st.sidebar.title("🔎 Filter")

# Date range filter (Task Assigned On)
date_col = "Task Assigned On"
if date_col in df.columns and df[date_col].notna().any():
    min_date = df[date_col].min().date()
    max_date = df[date_col].max().date()
    date_range = st.sidebar.date_input(
        "Task Assigned On",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        mask = (df[date_col].dt.date >= start) & (df[date_col].dt.date <= end)
        df = df[mask | df[date_col].isna()]

# Priority filter
if "Priority Name" in df.columns:
    priorities = sorted(df["Priority Name"].dropna().unique().tolist())
    selected_priorities = st.sidebar.multiselect("Priority", priorities, default=priorities)
    if selected_priorities:
        df = df[df["Priority Name"].isin(selected_priorities)]

# SLA Class filter
if "SLA Class" in df.columns:
    sla_classes = sorted(df["SLA Class"].dropna().unique().tolist())
    selected_sla = st.sidebar.multiselect("SLA Class", sla_classes, default=sla_classes)
    if selected_sla:
        df = df[df["SLA Class"].isin(selected_sla)]

# Source File filter (only relevant when multiple files uploaded)
if "Source File" in df.columns and df["Source File"].nunique() > 1:
    sources = sorted(df["Source File"].unique().tolist())
    selected_sources = st.sidebar.multiselect("Data / Periode (Source File)", sources, default=sources)
    if selected_sources:
        df = df[df["Source File"].isin(selected_sources)]

# Category (Cluster) filter
if "Cluster" in df.columns and df["Cluster"].notna().any():
    clusters_available = sorted(df["Cluster"].dropna().unique().tolist())
    selected_clusters = st.sidebar.multiselect("Kategori Tiket", clusters_available, default=clusters_available)
    if selected_clusters:
        df = df[df["Cluster"].isin(selected_clusters) | df["Cluster"].isna()]

st.sidebar.markdown(f"**{len(df):,} tiket** setelah filter")

# ---------- Header ----------

st.title("🎫 Dashboard Monitoring Ticket IPMS")
source_names = ", ".join(f.name for f in uploaded_files)
st.caption(f"Sumber: {source_names} • {len(df):,} baris")

# ---------- Summary metrics ----------

total_tickets = len(df)

breached_pct = None
if "Breached" in df.columns:
    breached_pct = (df["Breached"].astype(str).str.strip().str.lower() == "true").mean() * 100 if len(df) else 0

fcr_pct = None
if "First Call Resolution" in df.columns:
    fcr = to_bool_series(df["First Call Resolution"])
    fcr_pct = fcr.mean() * 100 if len(df) else 0

avg_sla_duration = None
if "SLA Duration" in df.columns:
    sla_numeric = pd.to_numeric(df["SLA Duration"], errors="coerce")
    if sla_numeric.notna().any():
        avg_sla_duration = sla_numeric.mean()

open_pct = None
if "Status" in df.columns:
    closed_like = df["Status"].astype(str).str.lower().isin(["closed", "resolved"])
    open_pct = (~closed_like).mean() * 100 if len(df) else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Tiket", f"{total_tickets:,}")
c2.metric("SLA Breached", f"{breached_pct:.1f}%" if breached_pct is not None else "N/A")
c3.metric("First Call Resolution", f"{fcr_pct:.1f}%" if fcr_pct is not None else "N/A")
c4.metric("Masih Open", f"{open_pct:.1f}%" if open_pct is not None else "N/A")

st.divider()

# ---------- Row: Status breakdown + SLA performance ----------

col1, col2 = st.columns(2)

with col1:
    if "Status" in df.columns:
        status_counts = df["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        fig = px.pie(status_counts, names="Status", values="Count", title="Breakdown by Status", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    escalation_cols = [c for c in ["Escalation 1", "Escalation 2", "Escalation 3"] if c in df.columns]
    if "Breached" in df.columns or escalation_cols or "Waiting" in df.columns:
        st.markdown("**SLA Status Summary**")

        sla_cols = [c for c in ["Incident", "Breached", "Escalation 1", "Escalation 2", "Escalation 3", "Waiting", "Status"] if c in df.columns]
        tmp = df[sla_cols].copy()  # only the columns the SLA logic needs, not all 55
        tmp["SLA_Status"] = tmp.apply(compute_sla_status, axis=1)

        sla_summary = (
            tmp.groupby("SLA_Status")["Incident"]
            .count()
            .reset_index()
            .rename(columns={"Incident": "Jumlah"})
        )

        total = sla_summary["Jumlah"].sum()
        sla_summary["Persentase"] = (sla_summary["Jumlah"] / total * 100).round(2) if total else 0

        present_order = [s for s in SLA_STATUS_ORDER if s in sla_summary["SLA_Status"].values]
        sla_summary["Sort"] = sla_summary["SLA_Status"].apply(present_order.index)
        sla_summary = sla_summary.sort_values("Sort").drop(columns="Sort")

        sla_summary_display = sla_summary.copy()
        sla_summary_display["Persentase"] = sla_summary_display["Persentase"].apply(lambda x: f"{x:.1f}%")

        st.dataframe(sla_summary_display.reset_index(drop=True), use_container_width=True, hide_index=True)

# ---------- Row: Volume trend ----------

if date_col in df.columns and df[date_col].notna().any():
    trend = df.copy()
    trend["Date"] = trend[date_col].dt.to_period("D").dt.to_timestamp()
    trend_counts = trend.groupby("Date").size().reset_index(name="Tickets")
    fig = px.line(trend_counts, x="Date", y="Tickets", title="Volume Tiket per Hari (Task Assigned On)", markers=True)
    st.plotly_chart(fig, use_container_width=True)

# ---------- Row: Total Tiket Aplikasi IPMS per Bulan ----------

if "Task Assigned On" in df.columns:
    st.divider()
    st.subheader("📈 Total Tiket Aplikasi IPMS per Bulan")

    assigned_dt_month = pd.to_datetime(df["Task Assigned On"], errors="coerce")
    valid_assigned_month = assigned_dt_month.dropna()

    if not valid_assigned_month.empty:
        available_years = sorted(valid_assigned_month.dt.year.unique().tolist(), reverse=True)
        selected_year = st.selectbox("Tahun", available_years, key="monthly_ipms_year")

        month_names_id = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "July", "Agustus", "September", "Oktober", "November", "Desember",
        ]

        year_df = df[assigned_dt_month.dt.year == selected_year].copy()
        year_df["Month"] = assigned_dt_month[year_df.index].dt.month

        monthly_counts = year_df.groupby("Month")["Incident"].count().reindex(range(1, 13), fill_value=0)
        monthly_df = pd.DataFrame({
            "Bulan": month_names_id,
            "Total": monthly_counts.values,
        })
        monthly_df["Bulan"] = pd.Categorical(monthly_df["Bulan"], categories=month_names_id, ordered=True)

        import plotly.graph_objects as go

        fig_ipms = go.Figure()
        fig_ipms.add_trace(go.Scatter(
            x=monthly_df["Bulan"], y=monthly_df["Total"],
            mode="lines+markers+text",
            text=monthly_df["Total"],
            textposition="top center",
            line=dict(color="#4472C4", width=2),
            marker=dict(color="#4472C4", size=6),
            name=str(selected_year),
        ))
        fig_ipms.update_layout(
            title=f"Total Tiket Aplikasi IPMS Tahun {selected_year}",
            xaxis_tickangle=-30,
            yaxis_title=None,
            xaxis_title=None,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
            plot_bgcolor="white",
        )
        fig_ipms.update_yaxes(gridcolor="#e5e5e5")
        fig_ipms.update_xaxes(showgrid=False)
        st.plotly_chart(fig_ipms, use_container_width=True)
    else:
        st.info("Kolom Task Assigned On tidak punya tanggal yang valid.")

# ---------- Row: Weekday trend + Weekend per batch mingguan ----------

if date_col in df.columns and df[date_col].notna().any():
    st.divider()
    st.subheader("📅 Tren Penerimaan Tiket: Hari Kerja vs Weekend")

    min_wd, max_wd = df[date_col].min().date(), df[date_col].max().date()
    wd_range = st.date_input(
        "Periode analisis",
        value=(min_wd, max_wd),
        min_value=min_wd,
        max_value=max_wd,
        key="weekday_trend_range",
    )

    if isinstance(wd_range, tuple) and len(wd_range) == 2:
        wd_start, wd_end = wd_range

        period_df = df[
            (df[date_col].dt.date >= wd_start) & (df[date_col].dt.date <= wd_end)
        ].copy()
        period_df["DateOnly"] = period_df[date_col].dt.date
        period_df["Weekday"] = pd.to_datetime(period_df["DateOnly"]).dt.weekday

        daily = (
            period_df.groupby("DateOnly")["Incident"]
            .count()
            .reset_index()
            .rename(columns={"Incident": "New_Tickets"})
            .sort_values("DateOnly")
        )
        daily["Weekday"] = pd.to_datetime(daily["DateOnly"]).dt.weekday
        daily["Date_Label"] = pd.to_datetime(daily["DateOnly"]).dt.strftime("%d %b %Y")

        # Hari kerja: Senin-Jumat (0-4)
        daily_workday = daily[daily["Weekday"] < 5].copy()
        # Weekend: Sabtu-Minggu (5-6)
        weekend = daily[daily["Weekday"] >= 5].copy()

        if not daily_workday.empty:
            import plotly.graph_objects as go

            fig_wd = go.Figure()
            fig_wd.add_bar(
                x=daily_workday["Date_Label"], y=daily_workday["New_Tickets"],
                name="Tiket Harian", marker_color="skyblue",
                text=daily_workday["New_Tickets"], textposition="outside",
            )
            fig_wd.add_trace(go.Scatter(
                x=daily_workday["Date_Label"], y=daily_workday["New_Tickets"],
                mode="lines+markers", name="Trend Tiket",
                line=dict(color="#e74c3c", width=2.5),
            ))
            fig_wd.update_layout(
                title="Jumlah Penerimaan Tiket (Hari Kerja)",
                xaxis_title="Tanggal", yaxis_title="Jumlah New Tickets",
                xaxis_tickangle=45,
            )
            st.plotly_chart(fig_wd, use_container_width=True)
        else:
            st.info("Tidak ada tiket di hari kerja pada periode ini.")

        if not weekend.empty:
            # Batch mingguan otomatis: dikelompokkan per minggu kalender (Senin sebagai awal minggu)
            weekend["Week_Start"] = pd.to_datetime(weekend["DateOnly"]) - pd.to_timedelta(
                pd.to_datetime(weekend["DateOnly"]).dt.weekday, unit="D"
            )
            weekend["Week_End"] = weekend["Week_Start"] + pd.Timedelta(days=6)
            weekend["Batch"] = (
                weekend["Week_Start"].dt.strftime("%d %b")
                + " – "
                + weekend["Week_End"].dt.strftime("%d %b")
            )

            batch_totals = weekend.groupby("Batch")["New_Tickets"].sum().reset_index()
            # Urutkan batch berdasarkan tanggal, bukan alfabet
            batch_order = weekend.drop_duplicates("Batch").sort_values("Week_Start")["Batch"].tolist()
            batch_totals["Batch"] = pd.Categorical(batch_totals["Batch"], categories=batch_order, ordered=True)
            batch_totals = batch_totals.sort_values("Batch")

            st.markdown("**Jumlah Penerimaan Tiket (Weekend, per Batch Mingguan)**")
            metric_cols = st.columns(len(batch_totals))
            for col, (_, row) in zip(metric_cols, batch_totals.iterrows()):
                col.metric(row["Batch"], f"{int(row['New_Tickets']):,}")
        else:
            st.info("Tidak ada tiket di akhir pekan pada periode ini.")

# ---------- Row: Tabel Harian Detail (New, Accumulative, Resolved, Open, Waiting) ----------

resolved_col = next((c for c in ["Ticket Resolved On", "Ticket Closed On", "Resolved On"] if c in df.columns), None)

if "Task Assigned On" in df.columns and resolved_col is not None:
    st.divider()
    st.subheader("📋 Tabel Harian Detail Tiket")

    assigned_dt_full = pd.to_datetime(df["Task Assigned On"], errors="coerce")
    valid_assigned_full = assigned_dt_full.dropna()

    if not valid_assigned_full.empty:
        min_da, max_da = valid_assigned_full.min().date(), valid_assigned_full.max().date()
        daily_table_range = st.date_input(
            "Periode (Task Assigned On)",
            value=(min_da, max_da),
            min_value=min_da,
            max_value=max_da,
            key="daily_table_range",
        )

        if isinstance(daily_table_range, tuple) and len(daily_table_range) == 2:
            dt_start, dt_end = daily_table_range

            filtered = df[
                (assigned_dt_full.dt.date >= dt_start) & (assigned_dt_full.dt.date <= dt_end)
            ].copy()
            filtered["Task Assigned On"] = pd.to_datetime(filtered["Task Assigned On"], errors="coerce")
            filtered["DateOnly"] = filtered["Task Assigned On"].dt.date

            if filtered.empty:
                st.info("Tidak ada tiket pada periode ini.")
            else:
                # New Tickets per hari
                new_tickets = (
                    filtered.groupby("DateOnly")["Incident"]
                    .count()
                    .reset_index()
                    .rename(columns={"Incident": "New_Tickets"})
                )

                # Resolved per hari
                resolved = filtered.dropna(subset=[resolved_col]).copy()
                resolved["DateOnly_Resolved"] = resolved[resolved_col].dt.date
                resolved_daily = (
                    resolved.groupby("DateOnly_Resolved")["Incident"]
                    .count()
                    .reset_index()
                    .rename(columns={"Incident": "Resolved"})
                )

                daily_detail = pd.merge(
                    new_tickets, resolved_daily,
                    left_on="DateOnly", right_on="DateOnly_Resolved", how="left",
                ).drop(columns=["DateOnly_Resolved"], errors="ignore")
                daily_detail["Resolved"] = daily_detail["Resolved"].fillna(0)

                daily_detail = daily_detail.sort_values("DateOnly").reset_index(drop=True)
                daily_detail["Accumulative"] = daily_detail["New_Tickets"].cumsum()

                # Susun ulang: Accumulative di sebelah New_Tickets
                cols = daily_detail.columns.tolist()
                nt_idx = cols.index("New_Tickets")
                cols.insert(nt_idx + 1, cols.pop(cols.index("Accumulative")))
                daily_detail = daily_detail[cols]

                # Open per hari (belum resolved sampai hari itu)
                def count_open(d):
                    return filtered[
                        (filtered["Task Assigned On"].dt.date <= d)
                        & (filtered[resolved_col].isna() | (filtered[resolved_col].dt.date > d))
                    ].shape[0]

                daily_detail["Open"] = daily_detail["DateOnly"].apply(count_open)

                # Waiting Customer / Waiting 3rd Party per hari (numerik, > 0 dianggap sedang waiting)
                def waiting_count(d, col_name):
                    if col_name not in filtered.columns:
                        return 0
                    day_rows = filtered[filtered["DateOnly"] == d]
                    vals = pd.to_numeric(day_rows[col_name], errors="coerce").fillna(0)
                    return int((vals > 0).sum())

                daily_detail["Waiting_Customer"] = daily_detail["DateOnly"].apply(lambda d: waiting_count(d, "Waiting"))
                daily_detail["Waiting_3rd_Party"] = daily_detail["DateOnly"].apply(lambda d: waiting_count(d, "Waiting New"))

                # Closed per hari (Status == Closed, case-insensitive)
                if "Status" in filtered.columns:
                    status_clean_daily = filtered["Status"].astype(str).str.strip().str.lower()
                    closed_daily = (
                        filtered[status_clean_daily == "closed"]
                        .groupby("DateOnly")["Incident"]
                        .count()
                    )
                    daily_detail["Closed"] = daily_detail["DateOnly"].map(closed_daily).fillna(0).astype(int)
                else:
                    daily_detail["Closed"] = 0

                # Weekday only untuk tabel harian (Senin-Jumat)
                daily_detail["Weekday"] = pd.to_datetime(daily_detail["DateOnly"]).dt.weekday
                daily_workday_detail = daily_detail[daily_detail["Weekday"] < 5].drop(columns=["Weekday"]).reset_index(drop=True)
                daily_workday_detail["DateOnly"] = pd.to_datetime(daily_workday_detail["DateOnly"]).dt.strftime("%d %b %Y")

                st.markdown("**Tabel Harian (Senin–Jumat)**")
                st.dataframe(daily_workday_detail, use_container_width=True, hide_index=True)

                # Ringkasan weekend per batch mingguan otomatis
                weekend_detail = daily_detail[daily_detail["Weekday"] >= 5].copy()
                if not weekend_detail.empty:
                    weekend_detail["Week_Start"] = pd.to_datetime(weekend_detail["DateOnly"]) - pd.to_timedelta(
                        pd.to_datetime(weekend_detail["DateOnly"]).dt.weekday, unit="D"
                    )
                    weekend_detail["Week_End"] = weekend_detail["Week_Start"] + pd.Timedelta(days=6)
                    weekend_detail["Batch"] = (
                        weekend_detail["Week_Start"].dt.strftime("%d %b")
                        + " – "
                        + weekend_detail["Week_End"].dt.strftime("%d %b")
                    )

                    batch_order = weekend_detail.drop_duplicates("Batch").sort_values("Week_Start")["Batch"].tolist()
                    sum_cols = ["New_Tickets", "Accumulative", "Resolved", "Open", "Waiting_Customer", "Waiting_3rd_Party", "Closed"]
                    batch_weekend_df = weekend_detail.groupby("Batch")[sum_cols].sum().reset_index()
                    batch_weekend_df["Batch"] = pd.Categorical(batch_weekend_df["Batch"], categories=batch_order, ordered=True)
                    batch_weekend_df = batch_weekend_df.sort_values("Batch").reset_index(drop=True)

                    st.markdown("**Ringkasan Weekend per Batch Mingguan**")
                    st.dataframe(batch_weekend_df, use_container_width=True, hide_index=True)
    else:
        st.info("Kolom Task Assigned On tidak punya tanggal yang valid.")

# ---------- Row: Jumlah Tiket per Minggu ----------

if "Task Assigned On" in df.columns:
    st.divider()
    st.subheader("📊 Jumlah Tiket per Minggu")

    assigned_dt_wk = pd.to_datetime(df["Task Assigned On"], errors="coerce", dayfirst=True)
    valid_assigned_wk = assigned_dt_wk.dropna()

    if not valid_assigned_wk.empty:
        min_wk, max_wk = valid_assigned_wk.min().date(), valid_assigned_wk.max().date()
        weekly_range = st.date_input(
            "Periode (Task Assigned On)",
            value=(min_wk, max_wk),
            min_value=min_wk,
            max_value=max_wk,
            key="weekly_summary_range",
        )

        if isinstance(weekly_range, tuple) and len(weekly_range) == 2:
            wk_start, wk_end = weekly_range

            weekly_df = df[
                (assigned_dt_wk.dt.date >= wk_start) & (assigned_dt_wk.dt.date <= wk_end)
            ].copy()
            weekly_df["DateOnly"] = assigned_dt_wk[weekly_df.index].dt.date

            if weekly_df.empty:
                st.info("Tidak ada tiket pada periode ini.")
            else:
                tickets_per_day = weekly_df.groupby("DateOnly")["Incident"].count().reset_index()
                tickets_per_day.rename(columns={"Incident": "Total_Tickets"}, inplace=True)

                # Batch mingguan otomatis (per minggu kalender, Senin sebagai awal minggu)
                tickets_per_day["Week_Start"] = pd.to_datetime(tickets_per_day["DateOnly"]) - pd.to_timedelta(
                    pd.to_datetime(tickets_per_day["DateOnly"]).dt.weekday, unit="D"
                )
                tickets_per_day["Week_End"] = tickets_per_day["Week_Start"] + pd.Timedelta(days=6)
                tickets_per_day["Batch"] = (
                    tickets_per_day["Week_Start"].dt.strftime("%d %b")
                    + " – "
                    + tickets_per_day["Week_End"].dt.strftime("%d %b")
                )

                batches = tickets_per_day.groupby("Batch")["Total_Tickets"].sum().reset_index()
                batch_order = tickets_per_day.drop_duplicates("Batch").sort_values("Week_Start")["Batch"].tolist()
                batches["Batch"] = pd.Categorical(batches["Batch"], categories=batch_order, ordered=True)
                batches = batches.sort_values("Batch").reset_index(drop=True)

                import plotly.graph_objects as go

                fig_wk = go.Figure()
                fig_wk.add_bar(
                    x=batches["Batch"], y=batches["Total_Tickets"],
                    name="Total Tiket", marker_color="skyblue",
                    text=batches["Total_Tickets"], textposition="outside",
                )
                fig_wk.add_trace(go.Scatter(
                    x=batches["Batch"], y=batches["Total_Tickets"],
                    mode="lines+markers", name="Trend",
                    line=dict(color="red", width=2),
                ))
                fig_wk.update_layout(
                    title="Jumlah Tiket per Minggu",
                    xaxis_title="Minggu", yaxis_title="Total Tiket",
                )
                st.plotly_chart(fig_wk, use_container_width=True)
    else:
        st.info("Kolom Task Assigned On tidak punya tanggal yang valid.")

# ---------- Row: Unit / Team breakdown ----------

unit_col = next((c for c in ["Unit Level 1", "Bidang", "Owner Team"] if c in df.columns), None)
if unit_col:
    unit_counts = df[unit_col].value_counts().head(10).reset_index()
    unit_counts.columns = [unit_col, "Count"]
    fig = px.bar(unit_counts, x="Count", y=unit_col, orientation="h", title=f"Top 10 by {unit_col}")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# ---------- Row: Total Tiket per Support & per Tim ----------

if "Task Assign To" in df.columns:
    st.divider()
    st.subheader("👥 Total Tiket Diterima per Support")

    df["Team_Group"] = df["Task Assign To"].apply(get_team_group)

    team_options = ["ACN", "VIP", "IPMS", "PLN"]
    selected_teams = st.multiselect(
        "Filter Tim",
        team_options,
        default=team_options,
        key="support_team_filter",
    )

    # Per individu (mengikuti filter tim)
    df_team_filtered = df[df["Team_Group"].isin(selected_teams)] if selected_teams else df.iloc[0:0]
    user_stats = df_team_filtered.groupby("Task Assign To")["Incident"].count().reset_index()
    user_stats = user_stats.dropna(subset=["Task Assign To"]).sort_values("Incident", ascending=False)
    user_stats["Team"] = user_stats["Task Assign To"].apply(get_team_group)

    if user_stats.empty:
        st.info("Tidak ada data untuk tim yang dipilih.")
    else:
        fig = px.bar(
            user_stats,
            x="Task Assign To",
            y="Incident",
            color="Team",
            color_discrete_map=TEAM_COLOR_MAP,
            text="Incident",
            title="Jumlah Tiket per Support",
            labels={"Incident": "Jumlah Tiket", "Task Assign To": "Support"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_tickangle=45, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Tabel Jumlah Tiket per Support**")
        table_display = user_stats[["Task Assign To", "Incident"]].rename(
            columns={"Incident": "Jumlah Tiket"}
        ).reset_index(drop=True)
        st.dataframe(table_display, use_container_width=True, hide_index=True)

    # Per tim (agregat) — tetap tampilkan semua tim sebagai pembanding
    team_stats = df.groupby("Team_Group")["Incident"].count().reset_index()
    team_stats.columns = ["Team", "Incident"]
    total_all_support = int(team_stats["Incident"].sum())

    colT1, colT2 = st.columns([1, 2])
    with colT1:
        st.metric("Total Tiket (Semua Support)", f"{total_all_support:,}")
        st.dataframe(team_stats.sort_values("Incident", ascending=False), use_container_width=True, hide_index=True)
    with colT2:
        fig2 = px.bar(
            team_stats,
            x="Team",
            y="Incident",
            color="Team",
            color_discrete_map=TEAM_COLOR_MAP,
            text="Incident",
            title="Jumlah Tiket per Tim Support",
            labels={"Incident": "Total Tiket"},
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

# ---------- Row: Waiting for 3rd Party per Support ----------

if "Status" in df.columns and "Task Assign To" in df.columns and "Task Assigned On" in df.columns:
    st.divider()
    st.subheader("⏳ Tiket Waiting for 3rd Party per Support")

    assigned_dt = pd.to_datetime(df["Task Assigned On"], errors="coerce")
    valid_assigned = assigned_dt.dropna()

    if not valid_assigned.empty:
        min_a, max_a = valid_assigned.min().date(), valid_assigned.max().date()
        w3p_range = st.date_input(
            "Periode Task Assigned On",
            value=(min_a, max_a),
            min_value=min_a,
            max_value=max_a,
            key="w3p_date_range",
        )

        if isinstance(w3p_range, tuple) and len(w3p_range) == 2:
            w3p_start, w3p_end = w3p_range
            w3p_start_ts = pd.Timestamp(w3p_start)
            w3p_end_ts = pd.Timestamp(w3p_end) + pd.Timedelta(hours=23, minutes=59, seconds=59)

            waiting_3rd = df[
                (df["Status"] == "Waiting for 3rd Party")
                & (assigned_dt >= w3p_start_ts)
                & (assigned_dt <= w3p_end_ts)
            ].copy()

            if waiting_3rd.empty:
                st.info("Tidak ada tiket 'Waiting for 3rd Party' pada periode ini.")
            else:
                user_3rd = (
                    waiting_3rd[waiting_3rd["Task Assign To"].notna()]
                    .groupby("Task Assign To")["Incident"]
                    .count()
                    .reset_index()
                    .rename(columns={"Incident": "Jumlah_3rdParty"})
                    .sort_values("Jumlah_3rdParty", ascending=False)
                    .reset_index(drop=True)
                )

                fig = px.bar(
                    user_3rd,
                    x="Task Assign To",
                    y="Jumlah_3rdParty",
                    color="Jumlah_3rdParty",
                    color_continuous_scale="Blues",
                    text="Jumlah_3rdParty",
                    title="Jumlah Tiket Waiting for 3rd Party per Support",
                    labels={"Jumlah_3rdParty": "Jumlah Tiket", "Task Assign To": "Nama Support"},
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(xaxis_tickangle=25, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("**Tabel Jumlah Tiket 3rd Party per Support**")
                total_row = pd.DataFrame({
                    "Task Assign To": ["TOTAL"],
                    "Jumlah_3rdParty": [user_3rd["Jumlah_3rdParty"].sum()],
                })
                user_3rd_display = pd.concat([user_3rd, total_row], ignore_index=True)
                st.dataframe(user_3rd_display, use_container_width=True, hide_index=True)
    else:
        st.info("Kolom Task Assigned On tidak punya tanggal yang valid.")

# ---------- Row: Distribusi Durasi Waiting for 3rd Party ----------

if "Status" in df.columns and "Ticket Modified On" in df.columns and "Accepted On" in df.columns:
    st.divider()
    st.subheader("⏱️ Distribusi Durasi Waiting for 3rd Party")

    status_clean = df["Status"].astype(str).str.strip()
    waiting_3rd_dur = df[status_clean == "Waiting for 3rd Party"].copy()

    if waiting_3rd_dur.empty:
        st.info("Tidak ditemukan tiket 'Waiting for 3rd Party'.")
    else:
        waiting_3rd_dur["Ticket Modified On"] = pd.to_datetime(waiting_3rd_dur["Ticket Modified On"], errors="coerce")
        waiting_3rd_dur["Accepted On"] = pd.to_datetime(waiting_3rd_dur["Accepted On"], errors="coerce")
        waiting_3rd_dur["Tanggal_Acuan"] = waiting_3rd_dur[["Accepted On", "Ticket Modified On"]].min(axis=1)

        valid_acuan = waiting_3rd_dur["Tanggal_Acuan"].dropna()

        if valid_acuan.empty:
            st.info("Tidak ada tanggal acuan (Accepted On / Ticket Modified On) yang valid.")
        else:
            min_dur, max_dur = valid_acuan.min().date(), valid_acuan.max().date()
            dur_range = st.date_input(
                "Periode Tanggal Acuan",
                value=(min_dur, max_dur),
                min_value=min_dur,
                max_value=max_dur,
                key="duration_3rd_range",
            )

            if isinstance(dur_range, tuple) and len(dur_range) == 2:
                dur_start = pd.Timestamp(dur_range[0])
                dur_end = pd.Timestamp(dur_range[1]) + pd.Timedelta(hours=23, minutes=59, seconds=59)

                waiting_3rd_dur = waiting_3rd_dur[
                    (waiting_3rd_dur["Tanggal_Acuan"] >= dur_start)
                    & (waiting_3rd_dur["Tanggal_Acuan"] <= dur_end)
                ].copy()

                if waiting_3rd_dur.empty:
                    st.info("Tidak ada tiket pada periode ini.")
                else:
                    waiting_3rd_dur["Durasi_3rdParty_Hari"] = (dur_end - waiting_3rd_dur["Tanggal_Acuan"]).dt.days

                    waiting_3rd_dur["Kategori_Durasi"] = pd.cut(
                        waiting_3rd_dur["Durasi_3rdParty_Hari"],
                        bins=[0, 1, 3, float("inf")],
                        labels=["0-1 Hari", "1-3 Hari", "Di Atas 3 Hari"],
                        right=True,
                        include_lowest=True,
                    )

                    kategori_order = ["0-1 Hari", "1-3 Hari", "Di Atas 3 Hari"]
                    durasi_count = (
                        waiting_3rd_dur["Kategori_Durasi"]
                        .value_counts()
                        .reindex(kategori_order, fill_value=0)
                        .reset_index()
                    )
                    durasi_count.columns = ["Kategori Durasi", "Jumlah Tiket"]

                    colD1, colD2 = st.columns([1, 1])
                    with colD1:
                        fig_dur = px.bar(
                            durasi_count,
                            x="Kategori Durasi",
                            y="Jumlah Tiket",
                            text="Jumlah Tiket",
                            title=f"Distribusi Durasi ({dur_range[0]} – {dur_range[1]})",
                            color_discrete_sequence=["skyblue"],
                        )
                        fig_dur.update_traces(textposition="outside")
                        fig_dur.update_layout(height=350)
                        st.plotly_chart(fig_dur, use_container_width=True)
                    with colD2:
                        st.markdown("**Tabel Distribusi Durasi**")
                        st.dataframe(durasi_count, use_container_width=True, hide_index=True)

# ---------- Row: Kategori Jenis Tiket ----------

if "Cluster" in df.columns and df["Cluster"].notna().any():
    st.divider()
    st.subheader("🗂️ Kategori Jenis Tiket")
    st.caption("Dikategorikan otomatis dari kolom Description menggunakan TF-IDF + cosine similarity.")

    cat_df = df[df["Cluster"].notna()].copy()
    cluster_summary = cat_df.groupby("Cluster").agg(Total_Tickets=("Cluster", "count")).reset_index()
    total_all = cluster_summary["Total_Tickets"].sum()
    cluster_summary["Percentage"] = (cluster_summary["Total_Tickets"] / total_all * 100) if total_all else 0
    cluster_summary = cluster_summary.sort_values("Total_Tickets", ascending=False).reset_index(drop=True)

    total_row = pd.DataFrame({
        "Cluster": ["TOTAL"],
        "Total_Tickets": [total_all],
        "Percentage": [100.0],
    })
    cluster_summary_display = pd.concat([cluster_summary, total_row], ignore_index=True)
    cluster_summary_display["Percentage"] = cluster_summary_display["Percentage"].apply(lambda x: f"{x:.1f}%")

    colA, colB, colC = st.columns([1, 1, 1])

    with colA:
        st.dataframe(cluster_summary_display, use_container_width=True, hide_index=True)

    with colB:
        fig = px.bar(cluster_summary, x="Cluster", y="Total_Tickets", title="Jumlah Tiket per Kategori", text_auto=True)
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    with colC:
        fig = px.pie(cluster_summary, names="Cluster", values="Total_Tickets", title="Persentase Tiket per Kategori")
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------- Data table ----------

st.subheader("📋 Data Detail")

# Sending the whole table to the browser and building a CSV of every row on each rerun
# is what exhausts memory on large files, so show a preview and build the CSV on demand.
PREVIEW_ROWS = 2000
st.caption(f"Menampilkan {min(len(df), PREVIEW_ROWS):,} dari {len(df):,} baris. Untuk data lengkap, siapkan file CSV di bawah.")
st.dataframe(df.head(PREVIEW_ROWS), use_container_width=True, height=400)

if st.checkbox("Siapkan file CSV data terfilter (semua baris)", key="prep_csv"):
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download data terfilter (CSV)", csv, "filtered_tickets.csv", "text/csv")