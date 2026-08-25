"""
load_data.py - Part 1: Data Management
Initializes the SQLite database and loads cell-count.csv data.

Run with: python load_data.py
"""

import sqlite3
import csv
import os
import sys

DB_PATH = "teiko.db"
CSV_PATH = "cell-count.csv"

SCHEMA = """
-- Projects table: one row per project
CREATE TABLE IF NOT EXISTS projects (
    project_id   TEXT PRIMARY KEY
);

-- Subjects table: one row per patient/subject
CREATE TABLE IF NOT EXISTS subjects (
    subject_id   TEXT PRIMARY KEY,
    project_id   TEXT NOT NULL REFERENCES projects(project_id),
    condition    TEXT,
    age          INTEGER,
    sex          TEXT,
    treatment    TEXT,
    response     TEXT
);

-- Samples table: one row per biological sample
CREATE TABLE IF NOT EXISTS samples (
    sample_id                  TEXT PRIMARY KEY,
    subject_id                 TEXT NOT NULL REFERENCES subjects(subject_id),
    project_id                 TEXT NOT NULL REFERENCES projects(project_id),
    sample_type                TEXT,
    time_from_treatment_start  INTEGER
);

-- Cell counts table: one row per sample
CREATE TABLE IF NOT EXISTS cell_counts (
    sample_id    TEXT PRIMARY KEY REFERENCES samples(sample_id),
    b_cell       INTEGER,
    cd8_t_cell   INTEGER,
    cd4_t_cell   INTEGER,
    nk_cell      INTEGER,
    monocyte     INTEGER
);
"""


def init_db(conn):
    conn.executescript(SCHEMA)
    conn.commit()
    print("[load_data] Schema initialized.")


def load_csv(conn, csv_path):
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV file not found: {csv_path}")
        sys.exit(1)

    projects_seen = set()
    subjects_seen = set()
    samples_seen = set()

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    print(f"[load_data] Read {len(rows)} rows from {csv_path}")
    cur = conn.cursor()

    for row in rows:
        project_id = row["project"].strip()
        subject_id = row["subject"].strip()
        sample_id  = row["sample"].strip()

        if project_id not in projects_seen:
            cur.execute("INSERT OR IGNORE INTO projects (project_id) VALUES (?)", (project_id,))
            projects_seen.add(project_id)

        if subject_id not in subjects_seen:
            cur.execute(
                "INSERT OR IGNORE INTO subjects (subject_id, project_id, condition, age, sex, treatment, response) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (subject_id, project_id, row["condition"].strip(),
                 int(row["age"]) if row["age"].strip() else None,
                 row["sex"].strip() or None, row["treatment"].strip() or None,
                 row["response"].strip() or None)
            )
            subjects_seen.add(subject_id)

        if sample_id not in samples_seen:
            cur.execute(
                "INSERT OR IGNORE INTO samples (sample_id, subject_id, project_id, sample_type, time_from_treatment_start) VALUES (?, ?, ?, ?, ?)",
                (sample_id, subject_id, project_id, row["sample_type"].strip() or None,
                 int(row["time_from_treatment_start"]) if row["time_from_treatment_start"].strip() else None)
            )
            samples_seen.add(sample_id)

        cur.execute(
            "INSERT OR REPLACE INTO cell_counts (sample_id, b_cell, cd8_t_cell, cd4_t_cell, nk_cell, monocyte) VALUES (?, ?, ?, ?, ?, ?)",
            (sample_id,
             int(row["b_cell"]) if row["b_cell"].strip() else None,
             int(row["cd8_t_cell"]) if row["cd8_t_cell"].strip() else None,
             int(row["cd4_t_cell"]) if row["cd4_t_cell"].strip() else None,
             int(row["nk_cell"]) if row["nk_cell"].strip() else None,
             int(row["monocyte"]) if row["monocyte"].strip() else None)
        )

    conn.commit()
    print(f"[load_data] Inserted: {len(projects_seen)} projects | {len(subjects_seen)} subjects | {len(samples_seen)} samples | {len(rows)} cell-count rows")


def main():
    print(f"[load_data] Connecting to: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    init_db(conn)
    load_csv(conn, CSV_PATH)
    conn.close()
    print(f"[load_data] Done. Database: {DB_PATH}")


if __name__ == "__main__":
    main()
