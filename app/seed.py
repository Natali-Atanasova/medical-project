#!/usr/bin/env python3
"""Създава демо потребители и демо пациент (само HMAC токен, без ЕГН в базата).

  python -m app.seed
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import db  # noqa: E402

DEMO_EGN = "9110063623"   # синтетичен; не е истинско лице
ADMIN_PASSWORD = os.environ.get("MEDICAL_ADMIN_PASSWORD", "admin12345")
DOCTOR_PASSWORD = os.environ.get("MEDICAL_DOCTOR_PASSWORD", "doctor12345")


def main():
    path = os.environ.get("MEDICAL_DB", db.DEFAULT_DB)
    database = db.Database(path)
    admin = database.create_user("admin", ADMIN_PASSWORD, "admin", "Администратор")
    doctor = database.create_user("doctor", DOCTOR_PASSWORD, "doctor", "Д-р Демо")
    token = db.patient_token(DEMO_EGN)
    patient_id = database.get_or_create_patient(token, "Демо пациент")
    database.grant_access(doctor["id"], patient_id)
    print(f"База: {path}")
    print(f"admin  / {ADMIN_PASSWORD}")
    print(f"doctor / {DOCTOR_PASSWORD}")
    print(f"Демо ЕГН за търсене: {DEMO_EGN} (показва се като {db.mask_egn(DEMO_EGN)})")
    print(f"Демо пациент id={patient_id}, token={token[:12]}…")


if __name__ == "__main__":
    main()
