"""
AI Health Prediction System — Streamlit App
============================================
Full CRUD patient management with ML-based health prediction and detailed health reports.
"""

import re
from datetime import date, datetime

import pandas as pd
import streamlit as st

from database import (
    add_patient,
    delete_patient,
    get_patient_by_id,
    search_patients,
    update_patient,
    view_patients,
)
from ml_model import predict_health

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Health Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# GLOBAL CSS — Dark Theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0b1220 !important;
    font-family: 'Inter', sans-serif;
    color: #e2e8f0;
}
[data-testid="stHeader"] { background: rgba(11,18,32,0.0) !important; }
[data-testid="stAppViewContainer"] * { color: #e2e8f0; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #060c16 0%, #101c2e 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] * { color: #c8d8e8 !important; }
[data-testid="stSidebar"] .stRadio label { 
    padding: 8px 12px; border-radius: 8px; 
    transition: background .2s;
}
[data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,0.07); }

/* ── Page title ── */
h1 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 800 !important;
    color: #f1f5f9 !important;
    letter-spacing: -0.5px;
}

/* ── Cards ── */
.card {
    background: #131c2c;
    border-radius: 16px;
    padding: 28px 32px;
    box-shadow: 0 2px 10px rgba(0,0,0,.35), 0 1px 2px rgba(0,0,0,.3);
    margin-bottom: 20px;
    border: 1px solid #243044;
}

/* ── Section titles ── */
.section-title {
    font-size: .75rem;
    font-weight: 700;
    color: #5eb1eb;
    letter-spacing: .1em;
    text-transform: uppercase;
    margin-bottom: 16px;
    padding-bottom: 10px;
    border-bottom: 2px solid #243044;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Status badges ── */
.badge {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 999px;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: .04em;
}
.badge-green  { background: rgba(34,197,94,0.16);  color: #6ee7b7; border: 1px solid rgba(110,231,183,0.4); }
.badge-yellow { background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(252,211,77,0.4); }
.badge-red    { background: rgba(239,68,68,0.16);  color: #fca5a5; border: 1px solid rgba(252,165,165,0.4); }
.badge-blue   { background: rgba(59,130,246,0.16); color: #93c5fd; border: 1px solid rgba(147,197,253,0.4); }

/* ── Metric cards ── */
.metric-card {
    background: #131c2c;
    border-radius: 14px;
    padding: 22px 20px;
    text-align: center;
    box-shadow: 0 1px 6px rgba(0,0,0,.35);
    border: 1px solid #243044;
}
.metric-number { font-size: 2.2rem; font-weight: 800; color: #f1f5f9; line-height: 1; }
.metric-label  { font-size: .78rem; font-weight: 600; color: #94a3b8; margin-top: 6px; text-transform: uppercase; letter-spacing: .06em; }

/* ── Report header card ── */
.report-header {
    background: linear-gradient(135deg, #060c16 0%, #11304a 60%, #15527e 100%);
    border-radius: 18px;
    padding: 36px 40px;
    color: white;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
    border: 1px solid #1d3a55;
}
.report-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(255,255,255,0.04);
}
.report-header::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 40%;
    width: 160px; height: 160px;
    border-radius: 50%;
    background: rgba(255,255,255,0.03);
}
.report-title {
    font-size: 1.5rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 6px;
    letter-spacing: -0.3px;
}
.report-sub {
    font-size: .85rem;
    color: #93c5fd;
    font-weight: 500;
}
.report-badge {
    display: inline-block;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: .78rem;
    font-weight: 600;
    color: #bfdbfe;
    margin-top: 14px;
}

/* ── Parameter analysis blocks ── */
.param-block {
    background: #101a28;
    border-radius: 14px;
    padding: 20px 22px;
    border: 1px solid #243044;
    border-left: 5px solid #38bdf8;
    margin-bottom: 12px;
    position: relative;
}
.param-block.warn   { border-left-color: #f59e0b; background: #1c1708; border-color: #3d2f0e; border-left-color: #f59e0b; }
.param-block.danger { border-left-color: #ef4444; background: #1f1010; border-color: #3a1a1a; border-left-color: #ef4444; }
.param-block.ok     { border-left-color: #22c55e; background: #0d1d14; border-color: #1c3a27; border-left-color: #22c55e; }

.param-icon  { font-size: 1.4rem; margin-bottom: 6px; display: block; }
.param-name  { font-size: .7rem; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: .1em; margin-bottom: 4px; }
.param-value { font-size: 1.6rem; font-weight: 800; color: #f1f5f9; margin-bottom: 6px; line-height: 1; }
.param-unit  { font-size: .75rem; font-weight: 500; color: #64748b; margin-left: 2px; }
.param-remark { font-size: .78rem; color: #94a3b8; margin-top: 8px; }

/* ── Progress bar ── */
.prog-wrap { background: #243044; border-radius: 99px; height: 6px; margin: 8px 0 4px; }
.prog-fill { height: 6px; border-radius: 99px; transition: width .6s ease; }

/* ── AI Remarks section ── */
.remarks-card {
    background: linear-gradient(135deg, #0e1c2e 0%, #11253b 100%);
    border: 1px solid #234059;
    border-radius: 14px;
    padding: 24px 28px;
    margin-top: 4px;
}
.remarks-title {
    font-size: .7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .12em;
    color: #5eb1eb;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 6px;
}
.remarks-body {
    font-size: .93rem;
    color: #cbd9ea;
    line-height: 1.7;
    font-weight: 400;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #1c1708;
    border: 1px solid #4a3a10;
    border-left: 5px solid #f59e0b;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: .82rem;
    color: #fcd9a0;
    margin-top: 20px;
    line-height: 1.6;
}

/* ── Overall status banners ── */
.status-banner {
    border-radius: 12px;
    padding: 14px 20px;
    font-weight: 700;
    font-size: .95rem;
    margin: 12px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}
.status-green  { background: rgba(34,197,94,0.14);  color: #86efac; border: 1px solid rgba(134,239,172,0.35); }
.status-yellow { background: rgba(245,158,11,0.14); color: #fcd34d; border: 1px solid rgba(252,211,77,0.35); }
.status-red    { background: rgba(239,68,68,0.14);  color: #fca5a5; border: 1px solid rgba(252,165,165,0.35); }

/* ── Table ── */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid #243044; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    font-size: .9rem;
    height: 46px;
    width: 100%;
    transition: all .2s;
    letter-spacing: .01em;
    background: #1a2840;
    color: #e8edf3;
    border: 1px solid #2c3e58;
}
.stButton > button:hover {
    background: #223352;
    border-color: #3b5a82;
    color: #ffffff;
}
.stButton > button[kind="primary"] {
    background: #1d6fa4;
    border: 1px solid #2c8fce;
    color: #ffffff;
}
.stButton > button[kind="primary"]:hover {
    background: #2484c2;
}

/* ── Input fields ── */
.stTextInput input, .stNumberInput input, .stSelectbox select,
.stDateInput input, .stTextInput textarea {
    border-radius: 10px !important;
    border: 1px solid #2c3e58 !important;
    font-family: 'Inter', sans-serif !important;
    background: #0f1826 !important;
    color: #e8edf3 !important;
}
.stTextInput input::placeholder { color: #5b6b80 !important; }
.stTextInput input:focus, .stNumberInput input:focus {
    border-color: #1d6fa4 !important;
    box-shadow: 0 0 0 3px rgba(29,111,164,0.25) !important;
}
[data-baseweb="select"] > div {
    background: #0f1826 !important;
    border-color: #2c3e58 !important;
    color: #e8edf3 !important;
}
[data-testid="stNumberInput"] button { background: #1a2840 !important; color: #e8edf3 !important; }

/* ── Caption ── */
.stCaption, [data-testid="stCaptionContainer"] { color: #94a3b8 !important; font-size: .82rem; }

/* ── Divider ── */
hr { border-color: #243044 !important; }

/* ── Number input label fix ── */
.stNumberInput label {
    font-weight: 600 !important;
    color: #e8edf3 !important;
    font-size: .88rem !important;
}
.stTextInput label, .stSelectbox label, .stDateInput label {
    font-weight: 600 !important;
    color: #e8edf3 !important;
    font-size: .88rem !important;
}

/* ── Alerts (info / warning / error / success) ── */
[data-testid="stAlert"] { background: #131c2c !important; border: 1px solid #243044 !important; color: #e2e8f0 !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #131c2c !important;
    border: 1px solid #243044 !important;
    border-radius: 12px !important;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════
COL_NAMES = [
    "ID", "Full Name", "DOB", "Age", "Gender", "Email",
    "Blood Glucose (mg/dL)", "Haemoglobin (g/dL)", "Cholesterol (mg/dL)",
    "ML Prediction", "AI Remarks", "Created At",
]


def _calc_age(dob: date) -> int:
    today = date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _validate_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email))


def _badge(label: str) -> str:
    label_l = label.lower()
    if any(k in label_l for k in ("normal", "desirable", "healthy", "fit")):
        cls = "badge-green"
    elif any(k in label_l for k in ("borderline", "prediabetes", "mild", "elevated")):
        cls = "badge-yellow"
    else:
        cls = "badge-red"
    return f'<span class="badge {cls}">{label}</span>'


def _param_class(label: str) -> str:
    label_l = label.lower()
    if any(k in label_l for k in ("normal", "desirable", "healthy")):
        return "ok"
    elif any(k in label_l for k in ("borderline", "prediabetes", "mild", "elevated", "low")):
        return "warn"
    return "danger"


def _glucose_pct(val):
    return min(int((val / 300) * 100), 100)


def _hb_pct(val, gender):
    hi = 17.5 if gender == "Male" else 15.5
    return min(int((val / (hi * 1.3)) * 100), 100)


def _chol_pct(val):
    return min(int((val / 300) * 100), 100)


def _bar_color(pct, reverse=False):
    if reverse:
        return "#22c55e" if pct >= 70 else ("#f59e0b" if pct >= 40 else "#ef4444")
    return "#22c55e" if pct <= 50 else ("#f59e0b" if pct <= 70 else "#ef4444")


def _status_banner(condition: str) -> str:
    cond_l = condition.lower()
    if any(k in cond_l for k in ("healthy", "normal", "fit")):
        return f'<div class="status-banner status-green">🟢 {condition}</div>'
    elif "high risk" in cond_l:
        return f'<div class="status-banner status-red">🔴 {condition}</div>'
    else:
        return f'<div class="status-banner status-yellow">🟡 {condition}</div>'


def _render_param_block(icon, name, value, unit, status_label, pct, bar_color, ref_text):
    css = _param_class(status_label)
    return f"""
    <div class="param-block {css}">
      <span class="param-icon">{icon}</span>
      <div class="param-name">{name}</div>
      <div class="param-value">{value}<span class="param-unit">{unit}</span></div>
      <div class="prog-wrap"><div class="prog-fill" style="width:{pct}%;background:{bar_color}"></div></div>
      {_badge(status_label)}
      <div class="param-remark">📌 Reference: {ref_text}</div>
    </div>"""


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 4px 20px; text-align: center;'>
      <div style='font-size:2.2rem'>🩺</div>
      <div style='font-size:1.05rem; font-weight:800; color:#f0f9ff; margin-top:4px; letter-spacing:-0.2px;'>AI Health</div>
      <div style='font-size:.78rem; color:#7ab3d4; font-weight:500; letter-spacing:.08em; text-transform:uppercase;'>Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1px;background:rgba(255,255,255,0.08);margin-bottom:16px;'></div>", unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠 Health Prediction", "📋 Patient Records", "📄 Health Report", "✏️ Update Record"],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:1px;background:rgba(255,255,255,0.08);margin:16px 0;'></div>", unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════
# PAGE 1 — HEALTH PREDICTION
# ══════════════════════════════════════════════════════════════
if page == "🏠 Health Prediction":

    st.title("🩺 AI Health Prediction System")
    st.caption("Enter patient details and blood test values to generate a personalised ML-based health assessment.")
    st.markdown("")

    # ── Patient Info Card ─────────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">👤 Patient Information</p>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        full_name = st.text_input("Full Name *", placeholder="e.g. Arun Kumar")
    with c2:
        email = st.text_input("Email Address *", placeholder="arun@example.com")
    with c3:
        gender = st.selectbox("Gender *", ["Male", "Female", "Other"])

    c4, c5 = st.columns([2, 1])
    with c4:
        dob = st.date_input(
            "Date of Birth *",
            value=date(1990, 1, 1),
            min_value=date(1900, 1, 1),
            max_value=date.today(),
        )
    with c5:
        age = _calc_age(dob)
        st.text_input("Age (auto-calculated)", value=f"{age} years", disabled=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Lab Parameters Card ───────────────────────────────────
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">🩸 Laboratory Parameters</p>', unsafe_allow_html=True)
    st.caption("Enter fasting laboratory values for ML-based analysis.")
    st.markdown("")

    l1, l2, l3 = st.columns(3)
    with l1:
        st.markdown("**🩸 Blood Glucose Level**")
        glucose = st.number_input(
            "Blood Glucose (mg/dL) *",
            min_value=0.0, max_value=600.0, value=95.0, step=1.0,
            label_visibility="collapsed"
        )
        st.caption("📌 Normal fasting range: **70 – 99 mg/dL**")
    with l2:
        st.markdown("**💉 Haemoglobin Level**")
        haemoglobin = st.number_input(
            "Haemoglobin (g/dL) *",
            min_value=0.0, max_value=25.0, value=14.0, step=0.1,
            label_visibility="collapsed"
        )
        st.caption("📌 Normal: **Male 13.5–17.5 · Female 12.0–15.5 g/dL**")
    with l3:
        st.markdown("**🫀 Cholesterol Level**")
        cholesterol = st.number_input(
            "Total Cholesterol (mg/dL) *",
            min_value=0.0, max_value=600.0, value=170.0, step=1.0,
            label_visibility="collapsed"
        )
        st.caption("📌 Desirable: **< 200 mg/dL**")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Predict Button ────────────────────────────────────────
    predict_col, _ = st.columns([1, 3])
    with predict_col:
        predict_btn = st.button("🔍 Generate Health Prediction", type="primary")

    if predict_btn:
        errors = []
        if not full_name.strip():
            errors.append("Full Name is required.")
        if not email.strip() or not _validate_email(email):
            errors.append("A valid Email Address is required.")
        if age < 1:
            errors.append("Date of Birth must produce a valid age (≥ 1 year).")
        if glucose <= 0:
            errors.append("Blood Glucose must be greater than 0.")
        if haemoglobin <= 0:
            errors.append("Haemoglobin must be greater than 0.")
        if cholesterol <= 0:
            errors.append("Cholesterol must be greater than 0.")

        if errors:
            for e in errors:
                st.error(f"⛔ {e}")
        else:
            with st.spinner("Running ML model analysis…"):
                disease, overall_condition, param_statuses, remarks = predict_health(
                    glucose, haemoglobin, cholesterol, gender
                )

            add_patient(
                full_name.strip(), str(dob), age, gender, email.strip(),
                glucose, haemoglobin, cholesterol, disease, remarks,
            )

            all_records = view_patients()
            latest = all_records[0] if all_records else None
            if latest:
                st.session_state["last_patient_id"] = latest[0]

            st.markdown("---")

            # ── Report Header ──────────────────────────────────
            st.markdown(f"""
            <div class="report-header">
                <div class="report-title">🩺 Health Assessment Report</div>
                <div class="report-sub">
                    Generated on {datetime.now().strftime("%d %B %Y at %H:%M")} &nbsp;·&nbsp;
                    Powered by Random Forest ML Model
                </div>
                <div style="margin-top:16px; display:flex; gap:24px; flex-wrap:wrap;">
                    <div>
                        <div style="font-size:.7rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Patient</div>
                        <div style="font-size:1rem;font-weight:700;color:#fff;margin-top:2px;">{full_name.strip()}</div>
                    </div>
                    <div>
                        <div style="font-size:.7rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Age / Gender</div>
                        <div style="font-size:1rem;font-weight:700;color:#fff;margin-top:2px;">{age} yrs · {gender}</div>
                    </div>
                    <div>
                        <div style="font-size:.7rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">ML Diagnosis</div>
                        <div style="font-size:1rem;font-weight:700;color:#fff;margin-top:2px;">{disease}</div>
                    </div>
                    <div>
                        <div style="font-size:.7rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Date of Birth</div>
                        <div style="font-size:1rem;font-weight:700;color:#fff;margin-top:2px;">{dob.strftime("%d %b %Y")}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Overall status banner
            st.markdown(_status_banner(overall_condition), unsafe_allow_html=True)

            st.markdown("")

            # ── Parameter Analysis ─────────────────────────────
            st.markdown("""
            <div style='font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;
                        color:#5eb1eb;margin-bottom:14px;'>
                🩸 Blood Test Parameter Analysis
            </div>
            """, unsafe_allow_html=True)

            p1, p2, p3 = st.columns(3)
            with p1:
                gpct = _glucose_pct(glucose)
                gcol = _bar_color(gpct)
                ref_g = "70 – 99 mg/dL (fasting)"
                st.markdown(_render_param_block(
                    "🩸", "Blood Glucose Level",
                    glucose, " mg/dL",
                    param_statuses["blood_glucose"],
                    gpct, gcol, ref_g
                ), unsafe_allow_html=True)

            with p2:
                hpct = _hb_pct(haemoglobin, gender)
                hcol = _bar_color(hpct, reverse=True)
                ref_h = "13.5–17.5 g/dL" if gender == "Male" else "12.0–15.5 g/dL"
                st.markdown(_render_param_block(
                    "💉", "Haemoglobin Level",
                    haemoglobin, " g/dL",
                    param_statuses["haemoglobin"],
                    hpct, hcol, ref_h
                ), unsafe_allow_html=True)

            with p3:
                cpct = _chol_pct(cholesterol)
                ccol = _bar_color(cpct)
                st.markdown(_render_param_block(
                    "🫀", "Cholesterol Level",
                    cholesterol, " mg/dL",
                    param_statuses["cholesterol"],
                    cpct, ccol, "< 200 mg/dL (desirable)"
                ), unsafe_allow_html=True)

            st.markdown("")

            # ── AI Medical Remarks ─────────────────────────────
            st.markdown(f"""
            <div class="remarks-card">
                <div class="remarks-title">🤖 AI Medical Remarks</div>
                <div class="remarks-body">{remarks}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Disclaimer ─────────────────────────────────────
            st.markdown("""
            <div class="disclaimer">
                ⚕️ <strong>Medical Disclaimer:</strong> This report is generated by a machine learning model
                for health screening and informational purposes only. It does not constitute a clinical diagnosis,
                medical advice, or treatment plan. Please consult a qualified healthcare professional for
                personalised medical guidance.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")
            st.success("✅ Patient record saved successfully. View the full report from **📄 Health Report** in the sidebar.")


# ══════════════════════════════════════════════════════════════
# PAGE 2 — PATIENT RECORDS
# ══════════════════════════════════════════════════════════════
elif page == "📋 Patient Records":

    st.title("📋 Patient Records")
    st.caption("View, search, and manage all patient health records stored in the database.")
    st.markdown("")

    records = view_patients()
    total = len(records)
    healthy = sum(1 for r in records if any(k in r[9].lower() for k in ("fit", "healthy", "normal")))
    at_risk = total - healthy

    # Summary metrics
    st.markdown('<div class="card">', unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{total}</div>
            <div class="metric-label">Total Patients</div>
        </div>""", unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""
        <div class="metric-card" style="border-top:4px solid #22c55e;">
            <div class="metric-number" style="color:#4ade80">{healthy}</div>
            <div class="metric-label">Healthy / Normal</div>
        </div>""", unsafe_allow_html=True)
    with mc3:
        st.markdown(f"""
        <div class="metric-card" style="border-top:4px solid #ef4444;">
            <div class="metric-number" style="color:#f87171">{at_risk}</div>
            <div class="metric-label">At Risk</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if total == 0:
        st.info("📭 No patient records found. Use **🏠 Health Prediction** to add your first record.")
    else:
        # Search
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🔍 Search Records</p>', unsafe_allow_html=True)
        search_query = st.text_input("Search by patient name", placeholder="e.g. Arun Kumar")

        data = search_patients(search_query.strip()) if search_query.strip() else records

        if data:
            df = pd.DataFrame(data, columns=COL_NAMES)
            df_display = df.drop(columns=["AI Remarks"])
            st.dataframe(df_display, use_container_width=True, hide_index=True)

            with st.expander("🔎 View Full AI Remarks for All Records"):
                for _, row in df.iterrows():
                    st.markdown(
                        f"**#{int(row['ID'])} — {row['Full Name']}** &nbsp; {_badge(row['ML Prediction'])}",
                        unsafe_allow_html=True
                    )
                    st.markdown(f"""
                    <div class="remarks-card" style="margin-bottom:12px;">
                        <div class="remarks-body">{row['AI Remarks']}</div>
                    </div>""", unsafe_allow_html=True)
                    st.markdown("---")
        else:
            st.warning("⚠️ No records matched your search query.")
        st.markdown('</div>', unsafe_allow_html=True)

        # Delete
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🗑️ Delete Patient Record</p>', unsafe_allow_html=True)

        id_list = [r[0] for r in records]
        del_id = st.selectbox(
            "Select patient to delete",
            id_list,
            format_func=lambda x: f"ID {x} — {next((r[1] for r in records if r[0] == x), '')}",
        )
        st.warning(f"⚠️ Deleting **ID {del_id}** is permanent and cannot be undone.")
        del_col, _ = st.columns([1, 3])
        with del_col:
            if st.button("🗑️ Confirm Delete", type="primary"):
                delete_patient(del_id)
                st.success(f"✅ Record ID {del_id} deleted successfully.")
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE 3 — HEALTH REPORT
# ══════════════════════════════════════════════════════════════
elif page == "📄 Health Report":

    st.title("📄 Patient Health Report")
    st.caption("View a detailed, ML-powered health report for any stored patient record.")
    st.markdown("")

    records = view_patients()

    if not records:
        st.info("📭 No records available. Add a patient from **🏠 Health Prediction** first.")
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🔎 Select Patient</p>', unsafe_allow_html=True)

        id_list = [r[0] for r in records]
        default_idx = 0
        if "last_patient_id" in st.session_state:
            try:
                default_idx = id_list.index(st.session_state["last_patient_id"])
            except ValueError:
                default_idx = 0

        sel_id = st.selectbox(
            "Patient",
            id_list,
            index=default_idx,
            format_func=lambda x: f"ID {x} — {next((r[1] for r in records if r[0] == x), '')}",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        rec = get_patient_by_id(sel_id)
        if rec:
            (pid, db_name, db_dob, db_age, db_gender, db_email,
             db_glucose, db_hb, db_chol, db_pred, db_remarks, db_ts) = rec

            _, overall_cond, param_statuses, _ = predict_health(db_glucose, db_hb, db_chol, db_gender)

            # ── Report Header ──────────────────────────────────
            created_str = db_ts[:16] if db_ts else "N/A"
            try:
                dob_fmt = datetime.strptime(db_dob, "%Y-%m-%d").strftime("%d %b %Y")
            except Exception:
                dob_fmt = db_dob

            st.markdown(f"""
            <div class="report-header">
                <div class="report-title">🩺 Health Report — {db_name}</div>
                <div class="report-sub">Record #{pid} &nbsp;·&nbsp; Created: {created_str} &nbsp;·&nbsp; Powered by Random Forest ML Model</div>
                <div style="margin-top:16px; display:flex; gap:28px; flex-wrap:wrap;">
                    <div>
                        <div style="font-size:.68rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Date of Birth</div>
                        <div style="font-size:.95rem;font-weight:700;color:#fff;margin-top:2px;">{dob_fmt}</div>
                    </div>
                    <div>
                        <div style="font-size:.68rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Age / Gender</div>
                        <div style="font-size:.95rem;font-weight:700;color:#fff;margin-top:2px;">{db_age} yrs · {db_gender}</div>
                    </div>
                    <div>
                        <div style="font-size:.68rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">Email</div>
                        <div style="font-size:.95rem;font-weight:700;color:#fff;margin-top:2px;">{db_email}</div>
                    </div>
                    <div>
                        <div style="font-size:.68rem;color:#93c5fd;font-weight:600;text-transform:uppercase;letter-spacing:.1em;">ML Diagnosis</div>
                        <div style="font-size:.95rem;font-weight:700;color:#fff;margin-top:2px;">{db_pred}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Overall status
            st.markdown(_status_banner(overall_cond), unsafe_allow_html=True)
            st.markdown("")

            # ── Parameter Blocks ───────────────────────────────
            st.markdown("""
            <div style='font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;
                        color:#5eb1eb;margin-bottom:14px;'>
                🩸 Blood Test Parameter Analysis
            </div>
            """, unsafe_allow_html=True)

            p1, p2, p3 = st.columns(3)
            with p1:
                gpct = _glucose_pct(db_glucose)
                gcol = _bar_color(gpct)
                st.markdown(_render_param_block(
                    "🩸", "Blood Glucose Level",
                    db_glucose, " mg/dL",
                    param_statuses["blood_glucose"],
                    gpct, gcol, "70 – 99 mg/dL (fasting)"
                ), unsafe_allow_html=True)

            with p2:
                hpct = _hb_pct(db_hb, db_gender)
                hcol = _bar_color(hpct, reverse=True)
                ref_h = "13.5 – 17.5 g/dL" if db_gender == "Male" else "12.0 – 15.5 g/dL"
                st.markdown(_render_param_block(
                    "💉", "Haemoglobin Level",
                    db_hb, " g/dL",
                    param_statuses["haemoglobin"],
                    hpct, hcol, ref_h
                ), unsafe_allow_html=True)

            with p3:
                cpct = _chol_pct(db_chol)
                ccol = _bar_color(cpct)
                st.markdown(_render_param_block(
                    "🫀", "Cholesterol Level",
                    db_chol, " mg/dL",
                    param_statuses["cholesterol"],
                    cpct, ccol, "< 200 mg/dL (desirable)"
                ), unsafe_allow_html=True)

            st.markdown("")

            # ── AI Remarks ─────────────────────────────────────
            st.markdown(f"""
            <div class="remarks-card">
                <div class="remarks-title">🤖 AI Medical Remarks</div>
                <div class="remarks-body">{db_remarks}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Disclaimer ─────────────────────────────────────
            st.markdown("""
            <div class="disclaimer">
                ⚕️ <strong>Medical Disclaimer:</strong> This report is generated by a machine learning model
                for health screening and informational purposes only. It does not constitute a clinical diagnosis,
                medical advice, or treatment plan. Always consult a licensed healthcare professional for
                personalised medical guidance and treatment.
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")
            st.caption("💡 Tip: Use your browser's **Print → Save as PDF** to download and share this report.")


# ══════════════════════════════════════════════════════════════
# PAGE 4 — UPDATE RECORD
# ══════════════════════════════════════════════════════════════
elif page == "✏️ Update Record":

    st.title("✏️ Update Patient Record")
    st.caption("Load an existing record, modify values, and re-run the ML prediction.")
    st.markdown("")

    records = view_patients()

    if not records:
        st.info("📭 No records available. Add a patient from **🏠 Health Prediction** first.")
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">🔎 Select Record to Edit</p>', unsafe_allow_html=True)

        id_list = [r[0] for r in records]
        sel_id = st.selectbox(
            "Patient ID",
            id_list,
            format_func=lambda x: f"ID {x} — {next((r[1] for r in records if r[0] == x), '')}",
        )
        if st.button("📂 Load Record"):
            st.session_state["edit_id"] = sel_id
        st.markdown('</div>', unsafe_allow_html=True)

        if "edit_id" in st.session_state:
            rec = get_patient_by_id(st.session_state["edit_id"])
            if rec:
                (pid, db_name, db_dob, db_age, db_gender, db_email,
                 db_glucose, db_hb, db_chol, db_pred, db_remarks, db_ts) = rec

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(
                    f'<p class="section-title">✏️ Editing Record — ID {pid} · {db_name}</p>',
                    unsafe_allow_html=True
                )

                uc1, uc2, uc3 = st.columns([2, 2, 1])
                with uc1:
                    u_name = st.text_input("Full Name *", value=db_name, key="u_name")
                with uc2:
                    u_email = st.text_input("Email *", value=db_email, key="u_email")
                with uc3:
                    u_gender = st.selectbox(
                        "Gender *",
                        ["Male", "Female", "Other"],
                        index=["Male", "Female", "Other"].index(db_gender),
                        key="u_gender",
                    )

                uc4, uc5 = st.columns([2, 1])
                with uc4:
                    try:
                        parsed_dob = datetime.strptime(db_dob, "%Y-%m-%d").date()
                    except ValueError:
                        parsed_dob = date(1990, 1, 1)
                    u_dob = st.date_input(
                        "Date of Birth *",
                        value=parsed_dob,
                        min_value=date(1900, 1, 1),
                        max_value=date.today(),
                        key="u_dob",
                    )
                with uc5:
                    u_age = _calc_age(u_dob)
                    st.text_input("Age", value=f"{u_age} years", disabled=True)

                st.markdown("")
                st.markdown("""
                <div style='font-size:.7rem;font-weight:700;text-transform:uppercase;letter-spacing:.12em;
                            color:#5eb1eb;margin-bottom:12px;'>
                    🩸 Laboratory Parameters
                </div>
                """, unsafe_allow_html=True)

                ul1, ul2, ul3 = st.columns(3)
                with ul1:
                    st.markdown("**🩸 Blood Glucose Level**")
                    u_glucose = st.number_input(
                        "Blood Glucose (mg/dL) *",
                        min_value=0.0, max_value=600.0,
                        value=float(db_glucose), step=1.0,
                        key="u_gluc", label_visibility="collapsed"
                    )
                    st.caption("📌 Normal: **70 – 99 mg/dL**")
                with ul2:
                    st.markdown("**💉 Haemoglobin Level**")
                    u_hb = st.number_input(
                        "Haemoglobin (g/dL) *",
                        min_value=0.0, max_value=25.0,
                        value=float(db_hb), step=0.1,
                        key="u_hb", label_visibility="collapsed"
                    )
                    st.caption("📌 Normal: **M 13.5–17.5 · F 12.0–15.5**")
                with ul3:
                    st.markdown("**🫀 Cholesterol Level**")
                    u_chol = st.number_input(
                        "Total Cholesterol (mg/dL) *",
                        min_value=0.0, max_value=600.0,
                        value=float(db_chol), step=1.0,
                        key="u_chol", label_visibility="collapsed"
                    )
                    st.caption("📌 Desirable: **< 200 mg/dL**")

                st.markdown("")
                save_col, _ = st.columns([1, 3])
                with save_col:
                    if st.button("💾 Save & Re-Predict", type="primary"):
                        u_errors = []
                        if not u_name.strip():
                            u_errors.append("Full Name is required.")
                        if not u_email.strip() or not _validate_email(u_email):
                            u_errors.append("Valid Email is required.")

                        if u_errors:
                            for e in u_errors:
                                st.error(e)
                        else:
                            with st.spinner("Re-running ML model…"):
                                new_disease, new_condition, new_statuses, new_remarks = predict_health(
                                    u_glucose, u_hb, u_chol, u_gender
                                )
                            update_patient(
                                pid, u_name.strip(), str(u_dob), u_age, u_gender,
                                u_email.strip(), u_glucose, u_hb, u_chol,
                                new_disease, new_remarks,
                            )
                            st.success(f"✅ Record ID {pid} updated successfully.")
                            st.markdown("**Updated Prediction:**")
                            st.markdown(_status_banner(new_condition), unsafe_allow_html=True)
                            st.markdown(f"""
                            <div class="remarks-card">
                                <div class="remarks-title">🤖 Updated AI Medical Remarks</div>
                                <div class="remarks-body">{new_remarks}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            del st.session_state["edit_id"]
                st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:.8rem; padding:10px 0; line-height:1.8;">
    🩺 <strong style="color:#cbd5e1;">AI Health Prediction System</strong> &nbsp;·&nbsp;
     &nbsp;·&nbsp;
    © 2026
</div>
""", unsafe_allow_html=True)