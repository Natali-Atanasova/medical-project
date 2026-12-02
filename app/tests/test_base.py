# -*- coding: utf-8 -*-
"""Тестове на базата/сигурността (без OCR)."""
import os
import sqlite3
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("MEDICAL_HMAC_KEY", "test-key-only-for-unit-tests")

from app import db  # noqa: E402

EGN = "9110063623"


class BaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.db")
        self.db = db.Database(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_token_is_not_egn(self):
        t = db.patient_token(EGN)
        self.assertEqual(t, db.patient_token(EGN))
        self.assertNotEqual(t, EGN)
        self.assertNotEqual(t, db.patient_token("3904083737"))
        with self.assertRaises(ValueError):
            db.patient_token("123")

    def test_password(self):
        h = db.hash_password("secret")
        self.assertTrue(db.verify_password("secret", h))
        self.assertFalse(db.verify_password("wrong", h))
        self.assertNotIn("secret", h)

    def test_access(self):
        admin = self.db.create_user("a", "pw", "admin", "A")
        doc = self.db.create_user("d", "pw", "doctor", "D")
        other = self.db.create_user("o", "pw", "doctor", "O")
        pid = self.db.get_or_create_patient(db.patient_token(EGN), "Демо")
        self.db.grant_access(doc["id"], pid)
        self.assertTrue(self.db.can_access(admin, pid))
        self.assertTrue(self.db.can_access(doc, pid))
        self.assertFalse(self.db.can_access(other, pid))
        self.assertTrue(self.db.can_access(admin, None))

    def test_audit_append_only(self):
        u = self.db.create_user("a", "pw", "admin", "A")
        self.db.audit(u["id"], "test", None, None, "127.0.0.1", "x")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db.db() as c:
                c.execute("UPDATE audit SET action='hacked'")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db.db() as c:
                c.execute("DELETE FROM audit")

    def test_documents(self):
        u = self.db.create_user("d", "pw", "doctor", "D")
        pid = self.db.get_or_create_patient(db.patient_token(EGN), "Демо")
        self.db.grant_access(u["id"], pid)
        did = self.db.create_document(u["id"], "x.jpg", "C:/tmp/x.jpg", "abc")
        self.db.update_document(did, patient_id=pid, status="done", specialty="Кардиология", review=0)
        d = self.db.get_document(did)
        self.assertEqual(d["status"], "done")
        self.assertTrue(self.db.can_view(u, d))
        self.assertEqual(len(self.db.list_documents(u)), 1)

    def test_egn_not_stored(self):
        self.db.get_or_create_patient(db.patient_token(EGN), "Демо")
        blobs = []
        for suffix in ("", "-wal", "-shm"):
            p = self.path + suffix
            if os.path.exists(p):
                with open(p, "rb") as f:
                    blobs.append(f.read())
        self.assertNotIn(EGN.encode(), b"".join(blobs))


if __name__ == "__main__":
    unittest.main()
