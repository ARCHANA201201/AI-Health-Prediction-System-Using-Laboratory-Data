import sqlite3

DB_PATH = "health.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name   TEXT    NOT NULL,
        dob         TEXT    NOT NULL,
        age         INTEGER NOT NULL,
        gender      TEXT    NOT NULL,
        email       TEXT    NOT NULL,
        blood_glucose   REAL NOT NULL,
        haemoglobin     REAL NOT NULL,
        cholesterol     REAL NOT NULL,
        prediction  TEXT    NOT NULL,
        ai_remarks  TEXT    NOT NULL,
        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()


def add_patient(full_name, dob, age, gender, email,
                blood_glucose, haemoglobin, cholesterol,
                prediction, ai_remarks):
    conn = get_connection()
    conn.execute("""
        INSERT INTO patients (
            full_name, dob, age, gender, email,
            blood_glucose, haemoglobin, cholesterol,
            prediction, ai_remarks
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (full_name, dob, age, gender, email,
          blood_glucose, haemoglobin, cholesterol,
          prediction, ai_remarks))
    conn.commit()
    conn.close()


def view_patients():
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM patients ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return [tuple(r) for r in rows]


def get_patient_by_id(patient_id):
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM patients WHERE id = ?", (patient_id,)
    ).fetchone()
    conn.close()
    return tuple(row) if row else None


def update_patient(patient_id, full_name, dob, age, gender, email,
                   blood_glucose, haemoglobin, cholesterol,
                   prediction, ai_remarks):
    conn = get_connection()
    conn.execute("""
        UPDATE patients
        SET full_name=?, dob=?, age=?, gender=?, email=?,
            blood_glucose=?, haemoglobin=?, cholesterol=?,
            prediction=?, ai_remarks=?
        WHERE id=?
    """, (full_name, dob, age, gender, email,
          blood_glucose, haemoglobin, cholesterol,
          prediction, ai_remarks, patient_id))
    conn.commit()
    conn.close()


def delete_patient(patient_id):
    conn = get_connection()
    conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    conn.commit()
    conn.close()


def search_patients(name):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM patients WHERE full_name LIKE ? ORDER BY id DESC",
        (f"%{name}%",)
    ).fetchall()
    conn.close()
    return [tuple(r) for r in rows]

def clear_database():
    conn = sqlite3.connect("health.db")
    cursor = conn.cursor()

    cursor.execute("DELETE FROM patients")

    conn.commit()
    conn.close()

    print("Database cleared successfully.")
# Initialise on import
init_db()
