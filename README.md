# 🩺 AI Health Prediction System

A professional Streamlit web application that predicts a patient's health condition using a trained **Random Forest** machine learning model, combined with standard medical reference ranges for Blood Glucose, Haemoglobin, and Total Cholesterol.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Health Prediction** | ML model (Random Forest) predicts disease classification |
| **Medical Range Check** | Blood Glucose, Haemoglobin & Cholesterol evaluated against WHO/clinical norms |
| **AI Remarks** | Detailed, paragraph-level clinical remarks per parameter |
| **Full CRUD** | Create · Read · Update · Delete patient records |
| **Patient Search** | Filter records by name |
| **Auto Age Calculation** | Age derived from Date of Birth automatically |
| **Gender-aware Haemoglobin** | Different reference ranges for male and female |
| **Input Validation** | Name, email format, and lab value checks before saving |
| **SQLite Storage** | Lightweight, file-based database — no server needed |
| **Clean UI** | Card-based layout with status badges and colour-coded indicators |

---

## 📋 Medical Reference Ranges Used

### Blood Glucose (Fasting)
| Range (mg/dL) | Classification |
|---|---|
| < 70 | Hypoglycaemia |
| 70 – 99 | Normal |
| 100 – 125 | Prediabetes |
| ≥ 126 | Diabetes Risk |

### Haemoglobin
| Gender | Normal Range (g/dL) |
|---|---|
| Male | 13.5 – 17.5 |
| Female | 12.0 – 15.5 |
| Below range | Anaemia Risk |

### Total Cholesterol
| Range (mg/dL) | Classification |
|---|---|
| < 200 | Desirable |
| 200 – 239 | Borderline High |
| ≥ 240 | High |

---

## 🗂️ Project Structure

```
Health_Prediction_App/
├── app.py                        # Main Streamlit application
├── database.py                   # SQLite CRUD operations
├── ml_model.py                   # ML prediction + AI remarks engine
├── health_prediction_model.pkl   # Trained Random Forest model
├── label_encoder.pkl             # Label encoder for prediction classes
├── health.db                     # SQLite database (auto-created)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/Health_Prediction_App.git
cd Health_Prediction_App
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 🖥️ Pages & Navigation

### 🏠 Health Prediction
- Enter patient's **Full Name**, **Date of Birth**, **Email**, **Gender**
- Enter **Blood Glucose**, **Haemoglobin**, and **Total Cholesterol**
- Click **Generate Health Prediction** to:
  - Run the ML model
  - Evaluate each parameter against medical norms
  - Display colour-coded status badges
  - Show detailed AI medical remarks
  - Save the record to the database

### 📋 Patient Records
- View **summary metrics** (Total / Healthy / At Risk)
- **Search** records by patient name
- **View full AI remarks** in an expandable section
- **Delete** records by selecting from a dropdown

### ✏️ Update Record
- Load any existing record by ID
- Edit patient details and lab values
- **Re-run the prediction** and save updated results

---

## 🤖 ML Model

- **Algorithm:** Random Forest Classifier
- **Features:** Blood Glucose (mg/dL), Haemoglobin (g/dL), Total Cholesterol (mg/dL)
- **Output:** Disease classification label (e.g., Fit, Diabetes, Anaemia, etc.)
- The model file (`health_prediction_model.pkl`) and label encoder (`label_encoder.pkl`) are pre-trained and bundled with the repository.

### 📊 Dataset

The model was trained on the **Diagnostic Pathology Test Results** dataset from Kaggle:

🔗 [Diagnostic Pathology Test Results — Kaggle](https://www.kaggle.com/datasets/pareshbadnore/diagnostic-pathology-test-results)

Credit: Paresh Badnore (dataset author).

---

## ⚕️ Disclaimer

> This application is intended for **health screening and educational purposes only**. It does not constitute a clinical diagnosis or medical advice. Always consult a qualified and licensed healthcare professional for diagnosis, treatment, and personalised medical guidance.

---

## 🛠️ Tech Stack

- **Frontend / UI** — [Streamlit](https://streamlit.io)
- **ML / Prediction** — [Scikit-Learn](https://scikit-learn.org), Joblib
- **Database** — SQLite (via Python `sqlite3`)
- **Data Handling** — Pandas
- **Language** — Python 3.10+

---
## 🔗 Live Demo

Try it instantly, no setup required:
👉 **https://ai-health-prediction-system-using-laboratory-data-vhqnsdigsarx.streamlit.app/**
## 📄 License

MIT License — free to use, modify, and distribute with attribution.
