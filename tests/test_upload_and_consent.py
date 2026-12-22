"""Tests for Phase 5: consent/audit redaction, file validation, upload vault & FastAPI UI."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.upload_routes import create_upload_router
from integrations.upload_service import SecureUploadService
from services.consent import ConsentAuditService, redact_sensitive_text
from services.document_checklist import DocumentChecklistEngine
from services.document_validation import validate_document_file


def _valid_pdf_bytes() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj\n"
        b"%%EOF\n"
    )


def _encrypted_pdf_bytes() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Encrypt 3 0 R >> endobj\n"
        b"3 0 obj << /Filter /Standard /V 2 >> endobj\n"
        b"%%EOF\n"
    )


def _png_bytes(width: int = 300, height: int = 300) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestConsentAndAudit(unittest.TestCase):
    def test_consent_lifecycle_and_audit_redaction(self) -> None:
        svc = ConsentAuditService()
        sid = "sess-consent-1"

        self.assertFalse(svc.has_active_consent(sid))
        svc.request_consent(session_id=sid, scope=["pan_card", "bank_statement_3m"])
        self.assertFalse(svc.has_active_consent(sid))

        svc.grant_consent(session_id=sid)
        self.assertTrue(svc.has_active_consent(sid))

        # Audit redaction scrubs sensitive identifiers & secrets
        ev = svc.record_audit(
            session_id=sid,
            event_type="debug_note",
            details={
                "note": "PAN ABCDE1234F Aadhaar 1234 5678 9012 acct 987654321098 otp: 441209"
            },
        )
        scrubbed = ev.details["note"]
        self.assertNotIn("ABCDE1234F", scrubbed)
        self.assertNotIn("1234 5678 9012", scrubbed)
        self.assertNotIn("987654321098", scrubbed)
        self.assertNotIn("441209", scrubbed)
        self.assertIn("[REDACTED_PAN]", scrubbed)
        self.assertIn("[REDACTED_SECRET]", scrubbed)

        svc.revoke_consent(session_id=sid)
        self.assertFalse(svc.has_active_consent(sid))
        self.assertEqual(svc.get_consent(sid).status, "revoked")  # type: ignore[union-attr]

    def test_redact_sensitive_text_helper(self) -> None:
        cleaned = redact_sensitive_text("password=MySecret123")
        self.assertNotIn("MySecret123", cleaned)


class TestDocumentValidation(unittest.TestCase):
    def test_accepts_valid_pdf_and_readable_png(self) -> None:
        pdf_res = validate_document_file(
            filename="hdfc_statement.pdf",
            content=_valid_pdf_bytes(),
            doc_category="banking",
        )
        self.assertTrue(pdf_res.is_valid)
        self.assertEqual(pdf_res.recommended_status, "validated")
        self.assertEqual(pdf_res.detected_mime, "application/pdf")

        png_res = validate_document_file(
            filename="pan_card.png",
            content=_png_bytes(400, 300),
            doc_category="identity",
        )
        self.assertTrue(png_res.is_valid)
        self.assertEqual(png_res.recommended_status, "validated")
        self.assertEqual(png_res.detected_mime, "image/png")

    def test_rejects_empty_unsupported_spoofed_lowres_and_malware(self) -> None:
        # Empty
        r_empty = validate_document_file(filename="a.pdf", content=b"")
        self.assertFalse(r_empty.is_valid)
        self.assertEqual(r_empty.recommended_status, "rejected")

        # Unsupported extension
        r_txt = validate_document_file(filename="notes.txt", content=b"hello " * 30)
        self.assertFalse(r_txt.is_valid)
        self.assertIn("unsupported_extension", r_txt.issues)

        # Spoofed PDF (plain text renamed to .pdf)
        r_spoof = validate_document_file(
            filename="fake.pdf", content=b"Not actually a PDF document " * 10
        )
        self.assertFalse(r_spoof.is_valid)
        self.assertIn("invalid_file_header", r_spoof.issues)

        # Low resolution image
        r_lowres = validate_document_file(
            filename="tiny.png", content=_png_bytes(50, 50)
        )
        self.assertFalse(r_lowres.is_valid)
        self.assertEqual(r_lowres.recommended_status, "rejected")

        # EICAR malware signature
        eicar = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
        r_mal = validate_document_file(filename="bad.pdf", content=eicar)
        self.assertFalse(r_mal.is_valid)
        self.assertEqual(r_mal.malware_status, "flagged")

    def test_encrypted_pdf_routes_to_human_review(self) -> None:
        res = validate_document_file(
            filename="locked_statement.pdf",
            content=_encrypted_pdf_bytes(),
            doc_category="banking",
        )
        self.assertFalse(res.is_valid)
        self.assertEqual(res.recommended_status, "human_review_required")
        self.assertIn("password-protected", res.customer_message.lower())


class TestSecureUploadServiceAndRoutes(unittest.TestCase):
    def test_upload_flow_and_revocation_over_fastapi_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            consent = ConsentAuditService()
            upload_svc = SecureUploadService(
                consent_service=consent,
                storage_dir=Path(tmpdir),
                base_url="http://localhost:7860",
            )
            checklist = DocumentChecklistEngine().generate_checklist(
                lender_name="Partner Bank A", customer_category="salaried"
            )
            sid = "sess-http-1"

            # Without consent, minting an upload link must fail
            with self.assertRaises(PermissionError):
                upload_svc.create_upload_session(session_id=sid, checklist=checklist)

            # Grant consent and create tokenised session
            consent.grant_consent(session_id=sid, scope=["pan_card", "bank_statement_3m"])
            sess, url = upload_svc.create_upload_session(
                session_id=sid, checklist=checklist
            )
            self.assertTrue(url.startswith("http://localhost:7860/upload/"))

            app = FastAPI()
            app.include_router(create_upload_router(upload_svc))
            client = TestClient(app)

            # 1. GET upload page renders checklist
            page = client.get(f"/upload/{sess.token}")
            self.assertEqual(page.status_code, 200)
            self.assertIn("Partner Bank A", page.text)
            self.assertIn("PAN Card", page.text)

            # 2. POST valid PDF -> validated and saved in local vault
            resp_ok = client.post(
                f"/upload/{sess.token}",
                data={"doc_id": "bank_statement_3m"},
                files={"file": ("statement.pdf", _valid_pdf_bytes(), "application/pdf")},
                headers={"accept": "application/json"},
            )
            self.assertEqual(resp_ok.status_code, 200)
            body_ok = resp_ok.json()
            self.assertEqual(body_ok["status"], "validated")
            self.assertTrue(body_ok["document_ref"].startswith("docref-"))

            # 3. POST invalid .txt -> rejected and NOT stored on disk
            resp_bad = client.post(
                f"/upload/{sess.token}",
                data={"doc_id": "pan_card"},
                files={"file": ("pan.txt", b"not a valid file " * 20, "text/plain")},
                headers={"accept": "application/json"},
            )
            self.assertEqual(resp_bad.status_code, 200)
            self.assertEqual(resp_bad.json()["status"], "rejected")

            # 4. GET status JSON & /upload/latest + /demo UI reflect live upload link
            status_resp = client.get(f"/upload/{sess.token}/status")
            self.assertEqual(status_resp.status_code, 200)
            docs_by_id = {d["doc_id"]: d for d in status_resp.json()["documents"]}
            self.assertEqual(docs_by_id["bank_statement_3m"]["status"], "validated")
            self.assertEqual(docs_by_id["pan_card"]["status"], "rejected")

            latest_resp = client.get(
                "/upload/latest",
                headers={"x-forwarded-proto": "https", "host": "13-48-56-226.nip.io"},
            )
            self.assertEqual(latest_resp.status_code, 200)
            latest_json = latest_resp.json()
            self.assertTrue(latest_json["active"])
            self.assertEqual(
                latest_json["upload_url"],
                f"https://13-48-56-226.nip.io/upload/{sess.token}",
            )

            demo_resp = client.get("/demo")
            self.assertEqual(demo_resp.status_code, 200)
            self.assertIn("/upload/latest", demo_resp.text)
            self.assertIn('src="/client"', demo_resp.text)

            # 5. Revoke consent -> link deactivated (410), /upload/latest inactive & local files deleted
            consent.revoke_consent(session_id=sid)
            upload_svc.revoke_session_uploads(sid)
            self.assertEqual(client.get(f"/upload/{sess.token}").status_code, 410)
            self.assertFalse(client.get("/upload/latest").json()["active"])
            self.assertFalse((Path(tmpdir) / sid).exists())


if __name__ == "__main__":
    unittest.main()
