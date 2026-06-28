import joblib

# Load trained model and label encoder
model = joblib.load("health_prediction_model.pkl")
le = joblib.load("label_encoder.pkl")

# ─────────────────────────────────────────────
# Standard Medical Reference Ranges
# ─────────────────────────────────────────────
RANGES = {
    "blood_glucose": {
        "normal":      (70, 99),
        "prediabetes": (100, 125),
        "diabetes":    126,
        "unit":        "mg/dL",
    },
    "haemoglobin": {
        "male_normal":   (13.5, 17.5),
        "female_normal": (12.0, 15.5),
        "low_threshold": 12.0,
        "unit":          "g/dL",
    },
    "cholesterol": {
        "desirable":    200,
        "borderline":   (200, 239),
        "high":         240,
        "unit":         "mg/dL",
    },
}


def _glucose_status(value):
    """Return (status_label, remark, is_abnormal)."""
    v = float(value)
    if v < 70:
        return ("Low (Hypoglycaemia)",
                f"Blood glucose is critically low at {v} mg/dL "
                f"(Normal: 70–99 mg/dL). Hypoglycaemia may cause dizziness, "
                f"confusion, or fainting. Immediate medical attention is advised.",
                True)
    elif v <= 99:
        return ("Normal",
                f"Blood glucose is {v} mg/dL and falls within the normal fasting "
                f"range (70–99 mg/dL), indicating healthy glucose metabolism.",
                False)
    elif v <= 125:
        return ("Prediabetes Range",
                f"Blood glucose is {v} mg/dL, which falls in the prediabetes range "
                f"(100–125 mg/dL). Lifestyle modifications — including diet, exercise, "
                f"and regular monitoring — are strongly recommended to prevent progression "
                f"to Type 2 Diabetes.",
                True)
    else:
        return ("High (Diabetes Risk)",
                f"Blood glucose is {v} mg/dL, exceeding the diabetes threshold "
                f"(≥ 126 mg/dL). This result is consistent with diabetes mellitus. "
                f"A confirmatory fasting plasma glucose test and HbA1c measurement "
                f"are recommended. Please consult an endocrinologist.",
                True)


def _haemoglobin_status(value, gender="Other"):
    """Return (status_label, remark, is_abnormal)."""
    v = float(value)
    low = 13.5 if gender == "Male" else 12.0
    high = 17.5 if gender == "Male" else 15.5

    if v < low:
        severity = "mild" if v >= (low - 2) else "moderate to severe"
        return ("Low (Anaemia Risk)",
                f"Haemoglobin is {v} g/dL, below the reference range for "
                f"{'men' if gender == 'Male' else 'women'} "
                f"({'13.5–17.5' if gender == 'Male' else '12.0–15.5'} g/dL). "
                f"This suggests {severity} anaemia, which may cause fatigue, "
                f"breathlessness, and pallor. Further investigation (iron studies, "
                f"B12, folate) is recommended.",
                True)
    elif v <= high:
        return ("Normal",
                f"Haemoglobin is {v} g/dL and is within the normal reference range "
                f"({'13.5–17.5' if gender == 'Male' else '12.0–15.5'} g/dL), "
                f"indicating healthy red blood cell levels.",
                False)
    else:
        return ("Elevated (Polycythaemia Risk)",
                f"Haemoglobin is {v} g/dL, above the normal upper limit. "
                f"Elevated haemoglobin may indicate polycythaemia or dehydration. "
                f"Clinical evaluation is recommended.",
                True)


def _cholesterol_status(value):
    """Return (status_label, remark, is_abnormal)."""
    v = float(value)
    if v < 200:
        return ("Desirable",
                f"Total cholesterol is {v} mg/dL, which is within the desirable range "
                f"(< 200 mg/dL), reflecting a lower risk of cardiovascular disease.",
                False)
    elif v <= 239:
        return ("Borderline High",
                f"Total cholesterol is {v} mg/dL, which falls in the borderline-high "
                f"range (200–239 mg/dL). Dietary changes, increased physical activity, "
                f"and a lipid panel (LDL, HDL, triglycerides) are advisable.",
                True)
    else:
        return ("High",
                f"Total cholesterol is {v} mg/dL, which is classified as high "
                f"(≥ 240 mg/dL). This significantly raises the risk of coronary artery "
                f"disease and stroke. A full lipid profile and cardiology review are "
                f"strongly recommended.",
                True)


def _overall_condition(glucose_abnormal, hb_abnormal, chol_abnormal, ml_disease):
    """Derive a plain-English overall health condition label."""
    abnormal_count = sum([glucose_abnormal, hb_abnormal, chol_abnormal])

    if ml_disease.lower() in ("fit", "healthy", "normal"):
        if abnormal_count == 0:
            return "Healthy — All Parameters Normal"
        elif abnormal_count == 1:
            return "Mild Risk — One Parameter Needs Attention"
        else:
            return "Moderate Risk — Multiple Parameters Abnormal"
    else:
        if abnormal_count == 0:
            return f"At Risk — ML Model Flags: {ml_disease}"
        elif abnormal_count == 1:
            return f"Elevated Risk — {ml_disease} (One Abnormal Parameter)"
        else:
            return f"High Risk — {ml_disease} (Multiple Abnormal Parameters)"


def predict_health(blood_glucose, haemoglobin, cholesterol, gender="Other"):
    """
    Run the ML model and generate detailed AI remarks.

    Returns
    -------
    disease : str
        Label from the trained model.
    overall_condition : str
        Plain-English condition summary.
    parameter_statuses : dict
        Per-parameter status label for UI badges.
    remarks : str
        Full paragraph-style AI remarks.
    """
    # ── ML prediction ──────────────────────────────────────────────────
    prediction = model.predict([[blood_glucose, haemoglobin, cholesterol]])
    disease = le.inverse_transform(prediction)[0]

    # ── Medical range evaluation ────────────────────────────────────────
    gluc_label, gluc_remark, gluc_bad = _glucose_status(blood_glucose)
    hb_label, hb_remark, hb_bad = _haemoglobin_status(haemoglobin, gender)
    chol_label, chol_remark, chol_bad = _cholesterol_status(cholesterol)

    overall_condition = _overall_condition(gluc_bad, hb_bad, chol_bad, disease)

    # ── Compose AI remarks ──────────────────────────────────────────────
    lines = [
        "**📊 Clinical Parameter Analysis**\n",
        f"• **Blood Glucose:** {gluc_remark}",
        f"• **Haemoglobin:** {hb_remark}",
        f"• **Cholesterol:** {chol_remark}",
        "",
        f"**🤖 Machine Learning Assessment:** The trained Random Forest model "
        f"classifies this patient as **{disease}** based on the provided "
        f"laboratory values.",
        "",
        "**⚕️ Recommendation:** " + (
            "All parameters are within acceptable medical ranges. Maintain a "
            "balanced diet, regular exercise, and annual health screening."
            if not any([gluc_bad, hb_bad, chol_bad])
            else "One or more parameters fall outside standard reference ranges. "
                 "It is strongly advised to consult a qualified healthcare professional "
                 "for further evaluation, confirmatory testing, and personalised "
                 "treatment planning."
        ),
        "",
        "_This report is generated for screening purposes only and does not "
        "constitute a medical diagnosis. Always consult a licensed physician._",
    ]

    parameter_statuses = {
        "blood_glucose":  gluc_label,
        "haemoglobin":    hb_label,
        "cholesterol":    chol_label,
    }

    return disease, overall_condition, parameter_statuses, "\n".join(lines)


# ── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    disease, condition, statuses, remarks = predict_health(140, 11.0, 220, "Female")
    print("Disease      :", disease)
    print("Condition    :", condition)
    print("Statuses     :", statuses)
    print()
    print(remarks)
