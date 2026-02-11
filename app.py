import io
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# Try PDF engine; fall back to HTML if missing
try:
    from fpdf import FPDF  # fpdf2 package
    FPDF_AVAILABLE = True
except Exception:
    FPDF_AVAILABLE = False

st.set_page_config(page_title="On-time Pickup/Delivery – Carrier View", layout="wide")

# ---------- Helpers ----------
@st.cache_data(show_spinner=False)
def smart_parse(series: pd.Series) -> pd.Series:
    """Parse datetimes robustly: try both dayfirst=False/True and keep the one with fewer NaT."""
    s1 = pd.to_datetime(series, errors="coerce", dayfirst=False, infer_datetime_format=True)
    s2 = pd.to_datetime(series, errors="coerce", dayfirst=True, infer_datetime_format=True)
    return s1 if s1.isna().mean() <= s2.isna().mean() else s2

def agg_counts(flag_series: pd.Series):
    on_time = int((flag_series == True).sum())
    late = int((flag_series == False).sum())
    total = on_time + late  # exclude NaN
    pct = (on_time / total * 100.0) if total > 0 else np.nan
    return on_time, late, total, pct

def prepare_analysis(df: pd.DataFrame):
    # Expected columns
    col_pickup = "Origin pick-up time"
    col_planned_origin_arrival = "Origin initial planned arrival time"
    col_actual_delivery = "Destination actual delivery time"
    col_planned_delivery = "Destination initial planned delivery time"
    col_carrier = "Current carrier"
    col_shipment_id = "Shipment ID"

    missing = [c for c in [col_pickup, col_planned_origin_arrival, col_actual_delivery,
                           col_planned_delivery, col_carrier, col_shipment_id] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse datetimes needed for the rules
    df[col_pickup + " (parsed)"] = smart_parse(df[col_pickup])
    df[col_planned_origin_arrival + " (parsed)"] = smart_parse(df[col_planned_origin_arrival])
    df[col_actual_delivery + " (parsed)"] = smart_parse(df[col_actual_delivery])
    df[col_planned_delivery + " (parsed)"] = smart_parse(df[col_planned_delivery])

    # Date-only comparisons
    df["pickup_date"] = df[col_pickup + " (parsed)"].dt.date
    df["planned_origin_arrival_date"] = df[col_planned_origin_arrival + " (parsed)"].dt.date
    df["actual_delivery_date"] = df[col_actual_delivery + " (parsed)"].dt.date
    df["planned_delivery_date"] = df[col_planned_delivery + " (parsed)"].dt.date

    # Flags (NaN when missing either side)
    df["On-time Pickup"] = np.where(
        df["pickup_date"].notna() & df["planned_origin_arrival_date"].notna() &
        (df["pickup_date"] == df["planned_origin_arrival_date"]),
        True,
        np.where(df["pickup_date"].isna() | df["planned_origin_arrival_date"].isna(), np.nan, False)
    )
    df["On-time Delivery"] = np.where(
        df["actual_delivery_date"].notna() & df["planned_delivery_date"].notna() &
        (df["actual_delivery_date"] == df["planned_delivery_date"]),
        True,
        np.where(df["actual_delivery_date"].isna() | df["planned_delivery_date"].isna(), np.nan, False)
    )

    # Per-shipment view
    per_shipment = df[[
        "Shipment ID", "Current carrier",
        "Origin initial planned arrival time", "Origin pick-up time", "On-time Pickup",
        "Destination initial planned delivery time", "Destination actual delivery time", "On-time Delivery"
    ]].copy()

    # By-carrier aggregation
    rows = []
    for carrier, g in df.groupby(col_carrier, dropna=False):
        on_pu, late_pu, tot_pu, pct_pu = agg_counts(g["On-time Pickup"])
        on_dl, late_dl, tot_dl, pct_dl = agg_counts(g["On-time Delivery"])
        rows.append({
            "Carrier": carrier if pd.notna(carrier) else "(Unknown)",
            "On-time Pickup Shipments": on_pu,
            "Late Pickup Shipments": late_pu,
            "% On-time Pickup": round(pct_pu, 2) if pd.notna(pct_pu) else np.nan,
            "On-time Delivery Shipments": on_dl,
            "Late Delivery Shipments": late_dl,
            "% On-time Delivery": round(pct_dl, 2) if pd.notna(pct_dl) else np.nan,
            "Total Considered (Pickup)": tot_pu,
            "Total Considered (Delivery)": tot_dl
        })
    carrier_summary = pd.DataFrame(rows).sort_values(by="Carrier").reset_index(drop=True)

    # Overall KPIs (counts + % + totals)
    overall = pd.DataFrame([{
        "Metric": "Pickup",
        "On-time": int((df["On-time Pickup"] == True).sum()),
        "Late": int((df["On-time Pickup"] == False).sum()),
        "Total Considered": int(((df["On-time Pickup"] == True) | (df["On-time Pickup"] == False)).sum()),
        "% On-time": round(((df["On-time Pickup"] == True).mean() * 100.0), 2)
                     if ((df["On-time Pickup"] == True) | (df["On-time Pickup"] == False)).any() else np.nan
    },{
        "Metric": "Delivery",
        "On-time": int((df["On-time Delivery"] == True).sum()),
        "Late": int((df["On-time Delivery"] == False).sum()),
        "Total Considered": int(((df["On-time Delivery"] == True) | (df["On-time Delivery"] == False)).sum()),
        "% On-time": round(((df["On-time Delivery"] == True).mean() * 100.0), 2)
                     if ((df["On-time Delivery"] == True) | (df["On-time Delivery"] == False)).any() else np.nan
    }])

    return per_shipment, carrier_summary, overall

def apply_top_bottom(df, metric_col, mode, n):
    """Return Top/Bottom-N by metric_col. If n is None, return all."""
    if df.empty:
        return df
    ascending = (mode == "Bottom")
    df2 = df.sort_values(by=metric_col, ascending=ascending)
    if n is None:
        return df2
    return df2.head(n)

def generate_pdf(per_shipment, carrier_summary, overall, meta):
    """Create a PDF with KPIs, top/bottom tables and a short glossary."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)

    def h1(text): 
        pdf.set_font("Helvetica", "B", 16); pdf.cell(0, 10, text, ln=True)
    def h2(text): 
        pdf.set_font("Helvetica", "B", 12); pdf.cell(0, 8, text, ln=True)
    def p(text): 
        pdf.set_font("Helvetica", "", 10); pdf.multi_cell(0, 6, text)

    # Cover
    pdf.add_page()
    h1("On-time Pickup & Delivery Report")
    p(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"Date filter: {meta['date_col']} from {meta['start']} to {meta['end']}")
    if meta.get("carriers"):
        p("Carrier filter: " + ", ".join(meta["carriers"]))
    p(f"Chart view: {meta['mode']} {meta['n_label']}")

    # KPI helpers
    def k(metric, field):
        try:
            return int(overall.loc[overall["Metric"]==metric, field].item())
        except Exception:
            return 0
    def pct(metric):
        try:
            val = overall.loc[overall["Metric"]==metric, "% On-time"].item()
            return f"{val:.2f}%" if pd.notna(val) else "—"
        except Exception:
            return "—"

    pdf.ln(2); h2("Overview KPIs")
    p(f"Pickup – % On-time: {pct('Pickup')} | Total Considered: {k('Pickup','Total Considered')} | "
      f"On-time: {k('Pickup','On-time')} | Late: {k('Pickup','Late')}")
    p(f"Delivery – % On-time: {pct('Delivery')} | Total Considered: {k('Delivery','Total Considered')} | "
      f"On-time: {k('Delivery','On-time')} | Late: {k('Delivery','Late')}")

    # Top/Bottom tables
    def add_table(df, title, col):
        pdf.ln(3); h2(title)
        df = df[["Carrier", col]].copy().head(20)   # limit to 20 rows
        pdf.set_font("Helvetica","B",10); pdf.cell(120,6,"Carrier",border=1); pdf.cell(40,6,col,border=1,ln=True)
        pdf.set_font("Helvetica","",10)
        for _, r in df.iterrows():
            pdf.cell(120,6,str(r["Carrier"])[:60],border=1)
            val = r[col]
            pdf.cell(40,6,("" if pd.isna(val) else f"{val:.2f}"),border=1,ln=True)

    pick_view = apply_top_bottom(carrier_summary.copy(), "% On-time Pickup", meta["mode"], meta["n"])
    del_view  = apply_top_bottom(carrier_summary.copy(), "% On-time Delivery", meta["mode"], meta["n"])
    add_table(pick_view, f"{meta['mode']} {meta['n_label']} by % On-time Pickup", "% On-time Pickup")
    add_table(del_view,  f"{meta['mode']} {meta['n_label']} by % On-time Delivery", "% On-time Delivery")

    # Glossary
    pdf.add_page(); h2("Definitions")
    p(
      "- On-time Pickup: calendar date of 'Origin pick-up time' matches the date of "
      "'Origin initial planned arrival time'.\n"
      "- On-time Delivery: calendar date of 'Destination actual delivery time' matches the date of "
      "'Destination initial planned delivery time'.\n"
      "- % On-time (carrier-level): On-time / (On-time + Late) × 100. Rows missing required timestamps "
      "are excluded from the denominator.\n"
      "- Total Considered: On-time + Late for each metric."
    )
    pdf.ln(2); h2("Columns expected in the CSV")
    p("Shipment ID, Current carrier, Origin initial planned arrival time, Origin pick-up time, "
      "Destination initial planned delivery time, Destination actual delivery time")

    # Return as BytesIO
    data = pdf.output(dest="S").encode("latin-1")
    return io.BytesIO(data)

def generate_html_report(per_shipment, carrier_summary, overall, meta):
    """Printable HTML fallback if PDF library isn't available yet."""
    def k(metric, field, default="0"):
        try:
            v = overall.loc[overall["Metric"]==metric, field].squeeze()
            return f"{int(v)}"
        except Exception:
            return default
    def pct(metric):
        try:
            v = overall.loc[overall["Metric"]==metric, "% On-time"].squeeze()
            return f"{v:.2f}%" if pd.notna(v) else "—"
        except Exception:
            return "—"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>On-time Report</title>
<style>
 body {{ font-family: Arial, sans-serif; margin: 24px; }}
 h1 {{ margin-bottom: 4px; }}
 h2 {{ margin-top: 28px; }}
 table {{ border-collapse: collapse; width: 100%; }}
 th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 12px; }}
 .kpis td {{ border: none; }}
 .muted {{ color:#666; }}
</style></head><body>
<h1>On-time Pickup & Delivery Report</h1>
<p class="muted">Generated: {pd.Timestamp.now():%Y-%m-%d %H:%M:%S}</p>
<p class="muted">Date filter: <b>{meta.get('date_col','None')}</b> from <b>{meta.get('start','—')}</b> to <b>{meta.get('end','—')}</b><br>
Carrier filter: <b>{', '.join(meta.get('carriers', []) or ['All'])}</b> &nbsp;|&nbsp;
Chart view: <b>{meta.get('mode','Top')} {meta.get('n_label','All')}</b></p>

<h2>Overview KPIs</h2>
<table class="kpis">
  <tr><td><b>Pickup – % On-time</b></td><td>{pct('Pickup')}</td></tr>
  <tr><td><b>Pickup – Total Considered</b></td><td>{k('Pickup','Total Considered')}</td></tr>
  <tr><td><b>Pickup – On-time</b></td><td>{k('Pickup','On-time')}</td></tr>
  <tr><td><b>Pickup – Late</b></td><td>{k('Pickup','Late')}</td></tr>
  <tr><td><b>Delivery – % On-time</b></td><td>{pct('Delivery')}</td></tr>
  <tr><td><b>Delivery – Total Considered</b></td><td>{k('Delivery','Total Considered')}</td></tr>
  <tr><td><b>Delivery – On-time</b></td><td>{k('Delivery','On-time')}</td></tr>
  <tr><td><b>Delivery – Late</b></td><td>{k('Delivery','Late')}</td></tr>
</table>

<h2>Definitions</h2>
<ul>
  <li><b>On-time Pickup</b>: calendar date of <code>Origin pick-up time</code> equals date of <code>Origin initial planned arrival time</code>.</li>
  <li><b>On-time Delivery</b>: calendar date of <code>Destination actual delivery time</code> equals date of <code>Destination initial planned delivery time</code>.</li>
  <li><b>% On-time (carrier)</b>: On-time / (On-time + Late) × 100. Rows with missing required timestamps are excluded.</li>
  <li><b>Total Considered</b>: On-time + Late for that metric.</li>
</ul>
</body></html>
"""
    return html.encode("utf-8")

# ---------- UI ----------
st.title("📦 On-time Pickup & Delivery (Same-date rule)")
st.caption("On-time = Actual and Initial Planned occur on the same calendar date. Export CSV and a printable report.")

with st.expander("Expected columns (must match exactly)"):
    st.write(
        """
        - `Shipment ID`
        - `Current carrier`
        - `Origin initial planned arrival time`
        - `Origin pick-up time`
        - `Destination initial planned delivery time`
        - `Destination actual delivery time`
        - (Optional filter) `Created time`
        """
    )

uploaded = st.file_uploader("Upload your CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to begin.")
    st.stop()

# Read CSV
try:
    df_raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

# ---------- Sidebar filters ----------
with st.sidebar:
    st.header("Filters")

    # Carrier filter
    carriers_present = sorted(df_raw.get("Current carrier", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
    carrier_filter = st.multiselect("Carrier", carriers_present, default=None)

    # Date range filter
    st.markdown("### Date range")
    candidate_date_cols = [
        "Created time",
        "Origin pick-up time",
        "Origin initial planned arrival time",
        "Destination actual delivery time",
        "Destination initial planned delivery time",
    ]
    existing_date_cols = [c for c in candidate_date_cols if c in df_raw.columns]
    if existing_date_cols:
        date_col_choice = st.selectbox("Filter by date column", existing_date_cols, index=0)
        parsed_for_slider = smart_parse(df_raw[date_col_choice])
        min_d = parsed_for_slider.dt.date.min()
        max_d = parsed_for_slider.dt.date.max()
        if pd.isna(min_d) or pd.isna(max_d):
            st.info("Selected date column has no valid dates; date filter disabled.")
            date_range = None
        else:
            default_range = (min_d, max_d)
            date_range = st.date_input("Choose date range", value=default_range, min_value=min_d, max_value=max_d)
            # Normalize to tuple
            if isinstance(date_range, tuple):
                start_date, end_date = date_range
            else:
                start_date = end_date = date_range
    else:
        date_col_choice = None
        date_range = None
        st.info("No date-like columns found for range filtering.")

    st.markdown("### Chart view")
    top_bottom_mode = st.selectbox("Show", ["Top", "Bottom"], index=0)
    n_choice = st.selectbox("How many carriers?", ["All", 5, 10, 20, 30], index=0)
    n_val = None if n_choice == "All" else int(n_choice)

    show_only_considered = st.checkbox(
        "Show only shipments with sufficient data (both pickup & delivery timestamps)", value=False
    )

# ---------- Apply date filter BEFORE analysis ----------
df = df_raw.copy()
if 'date_col_choice' in locals() and date_col_choice and date_range:
    parsed = smart_parse(df[date_col_choice])
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)  # inclusive end
    df = df[(parsed >= start_ts) & (parsed <= end_ts)]

# ---------- Compute analysis ----------
try:
    per_shipment, carrier_summary, overall = prepare_analysis(df.copy())
except Exception as e:
    st.error(str(e))
    st.stop()

# Apply carrier filter
if carrier_filter:
    per_shipment = per_shipment[per_shipment["Current carrier"].astype(str).isin(carrier_filter)]
    carrier_summary = carrier_summary[carrier_summary["Carrier"].astype(str).isin(carrier_filter)]

# Only-considered filter (both pickup & delivery timestamps present)
if show_only_considered:
    mask_pick = per_shipment["On-time Pickup"].isin([True, False])
    mask_del = per_shipment["On-time Delivery"].isin([True, False])
    per_shipment = per_shipment[mask_pick & mask_del]

# ---------- KPIs ----------
st.subheader("Overview KPIs")

row1 = st.columns(4)
pickup_pct = overall.loc[overall["Metric"] == "Pickup", "% On-time"].squeeze() if not overall.empty else np.nan
delivery_pct = overall.loc[overall["Metric"] == "Delivery", "% On-time"].squeeze() if not overall.empty else np.nan
pickup_considered = int(overall.loc[overall["Metric"] == "Pickup", "Total Considered"].squeeze()) if not overall.empty else 0
delivery_considered = int(overall.loc[overall["Metric"] == "Delivery", "Total Considered"].squeeze()) if not overall.empty else 0

row1[0].metric("Pickup – % On-time", f"{pickup_pct if pd.notna(pickup_pct) else '—'}%")
row1[1].metric("Delivery – % On-time", f"{delivery_pct if pd.notna(delivery_pct) else '—'}%")
row1[2].metric("Pickup – Total Considered", pickup_considered)
row1[3].metric("Delivery – Total Considered", delivery_considered)

row2 = st.columns(4)
pickup_ontime = int(overall.loc[overall["Metric"] == "Pickup", "On-time"].squeeze()) if not overall.empty else 0
pickup_late = int(overall.loc[overall["Metric"] == "Pickup", "Late"].squeeze()) if not overall.empty else 0
delivery_ontime = int(overall.loc[overall["Metric"] == "Delivery", "On-time"].squeeze()) if not overall.empty else 0
delivery_late = int(overall.loc[overall["Metric"] == "Delivery", "Late"].squeeze()) if not overall.empty else 0

row2[0].metric("Pickup – On-time (count)", pickup_ontime)
row2[1].metric("Pickup – Late (count)", pickup_late)
row2[2].metric("Delivery – On-time (count)", delivery_ontime)
row2[3].metric("Delivery – Late (count)", delivery_late)

# ---------- Charts ----------
st.subheader("By Carrier")

pickup_view = apply_top_bottom(carrier_summary.copy(), "% On-time Pickup", top_bottom_mode, n_val)
delivery_view = apply_top_bottom(carrier_summary.copy(), "% On-time Delivery", top_bottom_mode, n_val)

left, right = st.columns(2)
if not pickup_view.empty:
    title = f"{top_bottom_mode} {n_choice} by % On-time Pickup" if n_val else "All carriers by % On-time Pickup"
    chart_pu = (
        alt.Chart(pickup_view)
        .mark_bar()
        .encode(
            x=alt.X("Carrier:N", sort="-y", title="Carrier"),
            y=alt.Y("% On-time Pickup:Q", title="% On-time Pickup"),
            tooltip=list(pickup_view.columns)
        )
        .properties(title=title)
    )
    left.altair_chart(chart_pu, use_container_width=True)
else:
    left.info("No carriers to display (after filters).")

if not delivery_view.empty:
    title = f"{top_bottom_mode} {n_choice} by % On-time Delivery" if n_val else "All carriers by % On-time Delivery"
    chart_dl = (
        alt.Chart(delivery_view)
        .mark_bar()
        .encode(
            x=alt.X("Carrier:N", sort="-y", title="Carrier"),
            y=alt.Y("% On-time Delivery:Q", title="% On-time Delivery"),
            tooltip=list(delivery_view.columns)
        )
        .properties(title=title)
    )
    right.altair_chart(chart_dl, use_container_width=True)
else:
    right.info("No carriers to display (after filters).")

# ---------- Tables ----------
st.subheader("Carrier Summary Table")
st.dataframe(carrier_summary, use_container_width=True)

with st.expander("Per-shipment Details"):
    st.dataframe(per_shipment, use_container_width=True)

# ---------- Exports ----------
st.subheader("Export")

# CSVs
per_ship_csv = per_shipment.to_csv(index=False).encode("utf-8")
carrier_csv = carrier_summary.to_csv(index=False).encode("utf-8")
overall_csv = overall.to_csv(index=False).encode("utf-8")

c1, c2, c3 = st.columns(3)
c1.download_button("⬇️ Per-shipment CSV", per_ship_csv, file_name="per_shipment_with_flags.csv", mime="text/csv")
c2.download_button("⬇️ Carrier summary CSV", carrier_csv, file_name="carrier_summary.csv", mime="text/csv")
c3.download_button("⬇️ Overall KPIs CSV", overall_csv, file_name="overall_kpis.csv", mime="text/csv")

# PDF or HTML fallback
meta = {
    "date_col": date_col_choice if 'date_col_choice' in locals() and date_col_choice else "None",
    "start": str(start_date) if 'start_date' in locals() else "—",
    "end": str(end_date) if 'end_date' in locals() else "—",
    "carriers": carrier_filter,
    "mode": top_bottom_mode,
    "n": n_val,
    "n_label": str(n_choice),
}

if FPDF_AVAILABLE:
    pdf_bytes = generate_pdf(per_shipment, carrier_summary, overall, meta)
    st.download_button("📄 Download PDF report", data=pdf_bytes.getvalue(),
                       file_name="ontime_report.pdf", mime="application/pdf")
else:
    html_bytes = generate_html_report(per_shipment, carrier_summary, overall, meta)
    st.info("PDF engine not found yet. Download a printable HTML and use your browser’s **Print → Save as PDF**.")
    st.download_button("🧾 Download printable HTML", data=html_bytes,
                       file_name="ontime_report.html", mime="text/html")

# ---------- Notes ----------
with st.expander("Definitions / Parameters"):
    st.write(
        """
        **On-time Pickup**: calendar date of `Origin pick-up time` equals the date of `Origin initial planned arrival time`.  
        **On-time Delivery**: calendar date of `Destination actual delivery time` equals the date of `Destination initial planned delivery time`.  
        **% On-time (carrier-level)**: `On-time / (On-time + Late) × 100`. Rows with missing required timestamps are **excluded**.  
        **Total Considered**: `On-time + Late` for each metric.
        """
    )
