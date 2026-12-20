import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Jaya Jaya Institut — Dropout Early Warning System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1B365D 0%, #2B547E 100%);
            padding: 1.6rem 2rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.4rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: white;
        }
        .main-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.98rem;
            color: #DCE6F2;
        }
        .risk-card {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border-left: 6px solid;
            margin-bottom: 1rem;
        }
        .risk-high {
            background-color: #FDF2F2;
            border-left-color: #D94F4F;
            color: #7A1C1C;
        }
        .risk-medium {
            background-color: #FFFBEB;
            border-left-color: #D97706;
            color: #78350F;
        }
        .risk-low {
            background-color: #ECFDF5;
            border-left-color: #2A9D8F;
            color: #065F46;
        }
        .metric-box {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            text-align: center;
        }
        .metric-box .label {
            font-size: 0.82rem;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .metric-box .value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #1B365D;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Paths & Resource Loaders
# ==============================================================================
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"
DASH_DATA_PATH = BASE_DIR / "data" / "students_dashboard_clean.csv"

DEFAULT_COURSE_MAP = {
    33: "Biofuel Production Tech.",
    171: "Animation & Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt.",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_dashboard_data():
    if DASH_DATA_PATH.exists():
        return pd.read_csv(DASH_DATA_PATH)
    return None


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Approval_rate_1st_sem"] = np.where(
        d["Curricular_units_1st_sem_enrolled"] > 0,
        d["Curricular_units_1st_sem_approved"] / d["Curricular_units_1st_sem_enrolled"],
        0.0,
    )
    d["Approval_rate_2nd_sem"] = np.where(
        d["Curricular_units_2nd_sem_enrolled"] > 0,
        d["Curricular_units_2nd_sem_approved"] / d["Curricular_units_2nd_sem_enrolled"],
        0.0,
    )
    d["Grade_trend"] = d["Curricular_units_2nd_sem_grade"] - d["Curricular_units_1st_sem_grade"]
    d["Total_approved_units"] = (
        d["Curricular_units_1st_sem_approved"] + d["Curricular_units_2nd_sem_approved"]
    )
    return d


def classify_risk(prob: float):
    if prob >= 0.70:
        return "High Risk (>=70%)", "risk-high", "Risiko Tinggi — Perlu Intervensi Segera"
    if prob >= 0.40:
        return "Medium Risk (40-69%)", "risk-medium", "Risiko Sedang — Perlu Pemantauan Berkala"
    return "Low Risk (<40%)", "risk-low", "Risiko Rendah — Berada di Jalur Aman"


def generate_recommendations(row: dict, prob: float):
    flags = []
    actions = []

    if row["Tuition_fees_up_to_date"] == 0:
        flags.append("Pembayaran SPP tidak lancar / menunggak (faktor risiko terkuat: 86,6% historis dropout).")
        actions.append("Hubungi mahasiswa untuk opsi cicilan SPP, penundaan pembayaran, atau bantuan finansial darurat.")
    if row["Debtor"] == 1:
        flags.append("Mahasiswa memiliki catatan tunggakan/utang aktif (62,0% historis dropout).")
        actions.append("Jadwalkan konseling administrasi keuangan bersama bagian kemahasiswaan.")
    if row["Scholarship_holder"] == 0 and (row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1):
        actions.append("Evaluasi kelayakan mahasiswa untuk program beasiswa internal atau keringanan biaya.")

    app1 = row["Curricular_units_1st_sem_approved"] / max(row["Curricular_units_1st_sem_enrolled"], 1)
    app2 = row["Curricular_units_2nd_sem_approved"] / max(row["Curricular_units_2nd_sem_enrolled"], 1)

    if app2 < 0.50 or row["Curricular_units_2nd_sem_approved"] <= 2:
        flags.append(f"Tingkat kelulusan mata kuliah Semester 2 rendah ({app2*100:.0f}%, lulus {row['Curricular_units_2nd_sem_approved']} unit).")
        actions.append("Daftarkan ke program bimbingan akademik intensif / peer tutoring dan evaluasi beban SKS semester depan.")
    elif app1 < 0.50:
        flags.append(f"Tingkat kelulusan mata kuliah Semester 1 rendah ({app1*100:.0f}%).")
        actions.append("Lakukan sesi konsultasi rencana studi dengan dosen wali sebelum KRS berikutnya.")

    if row["Curricular_units_2nd_sem_grade"] < 10.0:
        flags.append(f"Rata-rata nilai Semester 2 di bawah ambang aman ({row['Curricular_units_2nd_sem_grade']:.1f}/20).")
        actions.append("Berikan kelas remedial atau pendampingan belajar pada mata kuliah inti.")

    if row["Curricular_units_2nd_sem_grade"] - row["Curricular_units_1st_sem_grade"] <= -2.0:
        flags.append("Terjadi penurunan performa nilai yang signifikan dari Semester 1 ke Semester 2.")
        actions.append("Lakukan asesmen konseling non-akademik untuk mendeteksi kendala pribadi/pekerjaan.")

    if row["Daytime_evening_attendance"] == 0:
        flags.append("Terdaftar di kelas malam (historis dropout lebih tinggi: 42,9%).")
        actions.append("Sediakan materi belajar asinkron/rekaman kelas agar fleksibel bagi mahasiswa pekerja.")

    if row["Age_at_enrollment"] >= 26:
        flags.append(f"Usia saat mendaftar relatif lebih dewasa ({row['Age_at_enrollment']} tahun).")
        actions.append("Tawarkan jadwal bimbingan fleksibel (daring/akhir pekan) yang sesuai komitmen kerja/keluarga.")

    if not flags:
        flags.append("Tidak ditemukan indikator risiko kritis pada profil akademik maupun finansial.")
        actions.append("Pertahankan pemantauan rutin standar dan dorong partisipasi kegiatan pengembangan diri.")

    if prob >= 0.70:
        actions.insert(0, "PRIORITAS UTAMA: Jadwalkan pertemuan 1-on-1 dengan dosen wali & konselor dalam 7 hari kerja.")

    return flags, actions


# ==============================================================================
# Load Artifacts
# ==============================================================================
if not MODEL_PATH.exists():
    st.error("Model belum ditemukan (`model/dropout_model.joblib`). Jalankan `notebook.ipynb` terlebih dahulu.")
    st.stop()

model = load_model()
metadata = load_metadata()
dash_df = load_dashboard_data()

course_map = {int(k): v for k, v in metadata.get("course_map", DEFAULT_COURSE_MAP).items()}
course_name_to_code = {v: k for k, v in sorted(course_map.items(), key=lambda x: x[1])}

# ==============================================================================
# Preset Profiles for Quick Testing
# ==============================================================================
PRESETS = {
    "Custom (Input Manual)": None,
    "Contoh: Risiko Tinggi (Menunggak SPP & Nilai Rendah)": {
        "Course": 9119,
        "Daytime_evening_attendance": 0,
        "Gender": 1,
        "Age_at_enrollment": 28,
        "Displaced": 0,
        "Admission_grade": 115.0,
        "Previous_qualification_grade": 118.0,
        "Tuition_fees_up_to_date": 0,
        "Debtor": 1,
        "Scholarship_holder": 0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 5,
        "Curricular_units_1st_sem_approved": 2,
        "Curricular_units_1st_sem_grade": 10.5,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 4,
        "Curricular_units_2nd_sem_approved": 1,
        "Curricular_units_2nd_sem_grade": 8.0,
    },
    "Contoh: Risiko Sedang (Performa Menurun di Sem 2)": {
        "Course": 9147,
        "Daytime_evening_attendance": 1,
        "Gender": 1,
        "Age_at_enrollment": 22,
        "Displaced": 1,
        "Admission_grade": 124.0,
        "Previous_qualification_grade": 126.0,
        "Tuition_fees_up_to_date": 1,
        "Debtor": 0,
        "Scholarship_holder": 0,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 7,
        "Curricular_units_1st_sem_approved": 4,
        "Curricular_units_1st_sem_grade": 11.8,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 6,
        "Curricular_units_2nd_sem_approved": 3,
        "Curricular_units_2nd_sem_grade": 10.5,
    },
    "Contoh: Risiko Rendah (Lancar SPP, Beasiswa & Nilai Baik)": {
        "Course": 9500,
        "Daytime_evening_attendance": 1,
        "Gender": 0,
        "Age_at_enrollment": 19,
        "Displaced": 1,
        "Admission_grade": 138.0,
        "Previous_qualification_grade": 140.0,
        "Tuition_fees_up_to_date": 1,
        "Debtor": 0,
        "Scholarship_holder": 1,
        "Curricular_units_1st_sem_enrolled": 6,
        "Curricular_units_1st_sem_evaluations": 6,
        "Curricular_units_1st_sem_approved": 6,
        "Curricular_units_1st_sem_grade": 14.2,
        "Curricular_units_2nd_sem_enrolled": 6,
        "Curricular_units_2nd_sem_evaluations": 6,
        "Curricular_units_2nd_sem_approved": 6,
        "Curricular_units_2nd_sem_grade": 14.6,
    },
}

# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎓 Jaya Jaya Institut")
    st.caption("Student Dropout Early Warning System")
    st.divider()

    preset_choice = st.selectbox(
        "Uji Cepat dengan Profil Contoh:",
        options=list(PRESETS.keys()),
        help="Pilih profil contoh untuk mengisi form prediksi secara otomatis.",
    )
    active_preset = PRESETS[preset_choice]

    st.divider()
    st.markdown("#### Performa Model Aktif")
    test_m = metadata.get("test_metrics", {})
    st.write(f"**Algoritma:** {metadata.get('model_name', 'ML Pipeline')}")
    if test_m:
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC", f"{test_m.get('roc_auc', 0):.3f}")
        c2.metric("F1 Dropout", f"{test_m.get('f1_score', 0):.3f}")
        c3, c4 = st.columns(2)
        c3.metric("Recall", f"{test_m.get('recall', 0):.3f}")
        c4.metric("Accuracy", f"{test_m.get('accuracy', 0):.3f}")

    st.divider()
    st.caption("Ambang Kategori Risiko:")
    st.markdown(
        "- 🔴 **High Risk:** `>= 70%`\n"
        "- 🟡 **Medium Risk:** `40% – 69%`\n"
        "- 🟢 **Low Risk:** `< 40%`"
    )

# ==============================================================================
# Main Header
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Jaya Jaya Institut — Student Dropout Early Warning System</h1>
        <p>Sistem deteksi dini berbasis Machine Learning untuk mengidentifikasi mahasiswa berisiko dropout dan merekomendasikan intervensi bimbingan khusus secara tepat sasaran.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Individu",
    "📂 Prediksi Massal (Batch CSV)",
    "📊 Ringkasan Cohort Aktif (Enrolled)",
])

# ==============================================================================
# TAB 1: Individual Prediction
# ==============================================================================
with tab1:
    st.subheader("Simulasi & Deteksi Dini Risiko Dropout Mahasiswa")
    st.caption("Masukkan data akademik, finansial, dan profil mahasiswa di bawah ini (atau pilih profil contoh di sidebar).")

    def pval(key, default):
        return active_preset[key] if active_preset else default

    with st.form("student_prediction_form"):
        col_acad, col_fin, col_prof = st.columns([1.2, 1.0, 1.0], gap="large")

        with col_acad:
            st.markdown("#### 1. Performa Akademik (Sem 1 & 2)")
            c_a1, c_a2 = st.columns(2)
            with c_a1:
                sem1_enrolled = st.number_input("Unit Diambil (Sem 1)", 0, 26, int(pval("Curricular_units_1st_sem_enrolled", 6)))
                sem1_eval = st.number_input("Evaluasi (Sem 1)", 0, 45, int(pval("Curricular_units_1st_sem_evaluations", 6)))
                sem1_approved = st.number_input("Unit Lulus (Sem 1)", 0, 26, int(pval("Curricular_units_1st_sem_approved", 5)))
                sem1_grade = st.number_input("Nilai Rata-rata (Sem 1)", 0.0, 20.0, float(pval("Curricular_units_1st_sem_grade", 12.5)), step=0.1)
            with c_a2:
                sem2_enrolled = st.number_input("Unit Diambil (Sem 2)", 0, 26, int(pval("Curricular_units_2nd_sem_enrolled", 6)))
                sem2_eval = st.number_input("Evaluasi (Sem 2)", 0, 45, int(pval("Curricular_units_2nd_sem_evaluations", 6)))
                sem2_approved = st.number_input("Unit Lulus (Sem 2)", 0, 26, int(pval("Curricular_units_2nd_sem_approved", 5)))
                sem2_grade = st.number_input("Nilai Rata-rata (Sem 2)", 0.0, 20.0, float(pval("Curricular_units_2nd_sem_grade", 12.5)), step=0.1)

        with col_fin:
            st.markdown("#### 2. Kondisi Finansial")
            tuition_opt = st.radio(
                "Status Pembayaran SPP",
                options=[1, 0],
                index=0 if pval("Tuition_fees_up_to_date", 1) == 1 else 1,
                format_func=lambda x: "Lancar (Up to Date)" if x == 1 else "Menunggak (Overdue)",
                horizontal=True,
            )
            debtor_opt = st.radio(
                "Memiliki Tunggakan / Utang (Debtor)",
                options=[0, 1],
                index=0 if pval("Debtor", 0) == 0 else 1,
                format_func=lambda x: "Tidak" if x == 0 else "Ya (Berutang)",
                horizontal=True,
            )
            scholar_opt = st.radio(
                "Penerima Beasiswa",
                options=[0, 1],
                index=0 if pval("Scholarship_holder", 0) == 0 else 1,
                format_func=lambda x: "Non-Beasiswa" if x == 0 else "Penerima Beasiswa",
                horizontal=True,
            )
            admission_grade = st.slider(
                "Nilai Ujian Masuk (Admission Grade)",
                95.0,
                190.0,
                float(pval("Admission_grade", 127.0)),
                step=0.5,
            )
            prev_grade = st.slider(
                "Nilai Kualifikasi Sebelumnya",
                95.0,
                190.0,
                float(pval("Previous_qualification_grade", 130.0)),
                step=0.5,
            )

        with col_prof:
            st.markdown("#### 3. Profil & Program Studi")
            default_course_name = course_map.get(int(pval("Course", 9147)), "Management")
            course_names = list(course_name_to_code.keys())
            course_idx = course_names.index(default_course_name) if default_course_name in course_names else 0
            selected_course_name = st.selectbox("Program Studi", options=course_names, index=course_idx)
            course_code = course_name_to_code[selected_course_name]

            age = st.number_input("Usia Saat Mendaftar (Tahun)", 17, 70, int(pval("Age_at_enrollment", 20)))
            gender_opt = st.selectbox(
                "Gender",
                options=[0, 1],
                index=0 if pval("Gender", 0) == 0 else 1,
                format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki",
            )
            att_opt = st.selectbox(
                "Waktu Kuliah",
                options=[1, 0],
                index=0 if pval("Daytime_evening_attendance", 1) == 1 else 1,
                format_func=lambda x: "Kelas Pagi / Siang" if x == 1 else "Kelas Malam",
            )
            displaced_opt = st.selectbox(
                "Status Perantau (Displaced)",
                options=[1, 0],
                index=0 if pval("Displaced", 1) == 1 else 1,
                format_func=lambda x: "Ya (Perantau)" if x == 1 else "Tidak",
            )

        submitted = st.form_submit_button("🔎 Prediksi Risiko Dropout", type="primary", width="stretch")

    if submitted:
        input_dict = {
            "Curricular_units_1st_sem_enrolled": sem1_enrolled,
            "Curricular_units_1st_sem_evaluations": sem1_eval,
            "Curricular_units_1st_sem_approved": min(sem1_approved, sem1_enrolled) if sem1_enrolled > 0 else sem1_approved,
            "Curricular_units_1st_sem_grade": sem1_grade,
            "Curricular_units_2nd_sem_enrolled": sem2_enrolled,
            "Curricular_units_2nd_sem_evaluations": sem2_eval,
            "Curricular_units_2nd_sem_approved": min(sem2_approved, sem2_enrolled) if sem2_enrolled > 0 else sem2_approved,
            "Curricular_units_2nd_sem_grade": sem2_grade,
            "Age_at_enrollment": age,
            "Admission_grade": admission_grade,
            "Previous_qualification_grade": prev_grade,
            "Tuition_fees_up_to_date": tuition_opt,
            "Debtor": debtor_opt,
            "Scholarship_holder": scholar_opt,
            "Gender": gender_opt,
            "Daytime_evening_attendance": att_opt,
            "Displaced": displaced_opt,
            "Course": course_code,
        }

        input_df = add_engineered_features(pd.DataFrame([input_dict]))
        prob_dropout = float(model.predict_proba(input_df)[0, 1])
        tier_label, css_class, headline = classify_risk(prob_dropout)

        st.markdown("---")
        st.markdown("### Hasil Prediksi & Rekomendasi Intervensi")

        st.markdown(
            f"""
            <div class="risk-card {css_class}">
                <h3 style="margin:0 0 0.35rem 0;">{headline}</h3>
                <p style="margin:0; font-size:1.05rem;">
                    Probabilitas Risiko Dropout: <strong>{prob_dropout*100:.1f}%</strong>
                    &nbsp;|&nbsp; Probabilitas Lulus: <strong>{(1-prob_dropout)*100:.1f}%</strong>
                    &nbsp;|&nbsp; Kategori: <strong>{tier_label}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(prob_dropout, 0.0), 1.0))

        m1, m2, m3, m4 = st.columns(4)
        app1_pct = input_df["Approval_rate_1st_sem"].iloc[0] * 100
        app2_pct = input_df["Approval_rate_2nd_sem"].iloc[0] * 100
        grade_trend = input_df["Grade_trend"].iloc[0]
        tot_app = int(input_df["Total_approved_units"].iloc[0])

        m1.metric("Approval Rate Sem 1", f"{app1_pct:.0f}%")
        m2.metric("Approval Rate Sem 2", f"{app2_pct:.0f}%")
        m3.metric("Tren Nilai (Sem 2 - Sem 1)", f"{grade_trend:+.1f}")
        m4.metric("Total Unit Lulus (Tahun 1)", f"{tot_app} unit")

        flags, actions = generate_recommendations(input_dict, prob_dropout)
        c_flag, c_act = st.columns(2, gap="large")
        with c_flag:
            st.markdown("#### ⚠️ Indikator Risiko Terdeteksi")
            for f in flags:
                st.markdown(f"- {f}")
        with c_act:
            st.markdown("#### ✅ Rekomendasi Tindakan Bimbingan")
            for a in actions:
                st.markdown(f"- {a}")

# ==============================================================================
# TAB 2: Batch CSV Prediction
# ==============================================================================
with tab2:
    st.subheader("Prediksi Massal (Batch Screening) via Upload CSV")
    st.write(
        "Unggah file CSV berisi data mahasiswa (format kolom sama dengan dataset `data.csv`, pemisah `,` atau `;`) "
        "untuk menghasilkan skor probabilitas risiko *dropout* dan daftar prioritas bimbingan secara otomatis."
    )

    required_cols = metadata.get("base_num_features", []) + metadata.get("cat_features", [])

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader("Upload file CSV mahasiswa", type=["csv"])
    with col_demo:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        use_sample = st.button("🧪 Uji dengan 794 Mahasiswa Aktif (Enrolled)", width="stretch")

    batch_df = None
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            sample_text = raw_bytes[:2000].decode("utf-8", errors="ignore")
            sep = ";" if sample_text.count(";") > sample_text.count(",") else ","
            batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=sep)
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
    elif use_sample and dash_df is not None:
        batch_df = dash_df[dash_df["Status"] == "Enrolled"][required_cols].copy().reset_index(drop=True)
        st.info("Menampilkan hasil screening massal pada 794 mahasiswa aktif (`Enrolled`) dari dataset Jaya Jaya Institut.")

    if batch_df is not None:
        missing_cols = [c for c in required_cols if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan pada file CSV: {', '.join(missing_cols)}")
        else:
            X_batch = add_engineered_features(batch_df[required_cols])
            probs = model.predict_proba(X_batch)[:, 1]
            tiers = [classify_risk(p)[0] for p in probs]

            result_df = batch_df.copy()
            result_df["Course_Name"] = result_df["Course"].map(course_map).fillna(result_df["Course"].astype(str))
            result_df["Dropout_Risk_Prob_%"] = np.round(probs * 100, 1)
            result_df["Risk_Tier"] = tiers
            result_df = result_df.sort_values("Dropout_Risk_Prob_%", ascending=False).reset_index(drop=True)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Mahasiswa", f"{len(result_df):,}")
            k2.metric("🔴 High Risk (>=70%)", f"{(result_df['Risk_Tier'] == 'High Risk (>=70%)').sum():,}")
            k3.metric("🟡 Medium Risk (40-69%)", f"{(result_df['Risk_Tier'] == 'Medium Risk (40-69%)').sum():,}")
            k4.metric("🟢 Low Risk (<40%)", f"{(result_df['Risk_Tier'] == 'Low Risk (<40%)').sum():,}")

            tier_filter = st.multiselect(
                "Filter Kategori Risiko:",
                options=["High Risk (>=70%)", "Medium Risk (40-69%)", "Low Risk (<40%)"],
                default=["High Risk (>=70%)", "Medium Risk (40-69%)"],
            )
            filtered = result_df[result_df["Risk_Tier"].isin(tier_filter)]

            display_cols = [
                "Course_Name",
                "Age_at_enrollment",
                "Tuition_fees_up_to_date",
                "Debtor",
                "Curricular_units_1st_sem_approved",
                "Curricular_units_2nd_sem_approved",
                "Curricular_units_2nd_sem_grade",
                "Dropout_Risk_Prob_%",
                "Risk_Tier",
            ]
            st.dataframe(filtered[display_cols], width="stretch", height=380)

            csv_out = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Hasil Prediksi Lengkap (.csv)",
                data=csv_out,
                file_name="hasil_prediksi_dropout_jaya_jaya_institut.csv",
                mime="text/csv",
                type="primary",
            )

# ==============================================================================
# TAB 3: Active Enrolled Cohort Overview
# ==============================================================================
with tab3:
    st.subheader("Ringkasan Pemantauan Mahasiswa Aktif (Cohort Enrolled)")
    if dash_df is None:
        st.warning("Dataset ringkasan (`data/students_dashboard_clean.csv`) belum tersedia.")
    else:
        enr = dash_df[dash_df["Status"] == "Enrolled"].copy()
        n_total = len(enr)
        n_high = int((enr["Risk_Tier"] == "High Risk (>=70%)").sum())
        n_med = int((enr["Risk_Tier"] == "Medium Risk (40-69%)").sum())
        n_low = int((enr["Risk_Tier"] == "Low Risk (<40%)").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Mahasiswa Aktif", f"{n_total:,}")
        c2.metric("🔴 High Risk", f"{n_high:,}", f"{n_high/n_total*100:.1f}% dari aktif", delta_color="inverse")
        c3.metric("🟡 Medium Risk", f"{n_med:,}", f"{n_med/n_total*100:.1f}% dari aktif", delta_color="off")
        c4.metric("🟢 Low Risk", f"{n_low:,}", f"{n_low/n_total*100:.1f}% dari aktif", delta_color="normal")

        st.markdown("---")
        col_g1, col_g2 = st.columns(2, gap="large")

        with col_g1:
            st.markdown("#### Distribusi Kategori Risiko (Enrolled)")
            tier_order = ["High Risk (>=70%)", "Medium Risk (40-69%)", "Low Risk (<40%)"]
            counts = enr["Risk_Tier"].value_counts().reindex(tier_order)
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(
                ["High Risk", "Medium Risk", "Low Risk"],
                counts.values,
                color=["#D94F4F", "#E9B44C", "#2A9D8F"],
                width=0.52,
            )
            for b, v in zip(bars, counts.values):
                ax.text(b.get_x() + b.get_width()/2, v + 8, f"{v} ({v/n_total*100:.1f}%)", ha="center", fontweight="bold")
            ax.set_ylabel("Jumlah Mahasiswa")
            ax.set_ylim(0, counts.max() * 1.18)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig, width="stretch")

        with col_g2:
            st.markdown("#### Top 8 Program Studi dengan Mahasiswa Aktif High Risk Terbanyak")
            high_by_course = (
                enr[enr["Risk_Tier"] == "High Risk (>=70%)"]
                .groupby("Course_Name")
                .size()
                .sort_values(ascending=True)
                .tail(8)
            )
            fig2, ax2 = plt.subplots(figsize=(6.5, 4))
            bars2 = ax2.barh(high_by_course.index, high_by_course.values, color="#1B365D", height=0.65)
            for b, v in zip(bars2, high_by_course.values):
                ax2.text(v + 0.6, b.get_y() + b.get_height()/2, f"{v}", va="center", fontweight="bold")
            ax2.set_xlabel("Jumlah Mahasiswa Aktif High Risk")
            ax2.set_xlim(0, high_by_course.max() * 1.18)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.grid(axis="x", linestyle="--", alpha=0.4)
            st.pyplot(fig2, width="stretch")
