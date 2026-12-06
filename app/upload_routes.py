"""FastAPI routes serving the local secure document upload portal (Phase 5 MVP)."""

from __future__ import annotations

from html import escape

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from app.dependencies import get_upload_service
from integrations.upload_service import SecureUploadService, UploadSession

_STATUS_BADGE_COLORS: dict[str, tuple[str, str]] = {
    "validated": ("#065f46", "#d1fae5"),
    "uploaded": ("#1e40af", "#dbeafe"),
    "rejected": ("#991b1b", "#fee2e2"),
    "human_review_required": ("#92400e", "#fef3c7"),
    "upload_pending": ("#374151", "#f3f4f6"),
    "requested": ("#374151", "#f3f4f6"),
}


def _render_upload_page(
    *,
    upload_session: UploadSession,
    upload_service: SecureUploadService,
    banner_message: str | None = None,
    banner_is_error: bool = False,
) -> str:
    records = upload_service.get_session_document_records(upload_session.session_id)

    rows_html: list[str] = []
    options_html: list[str] = []
    for doc in upload_session.allowed_docs:
        doc_id = doc["doc_id"]
        rec = records.get(doc_id)
        status = rec.status if rec else "upload_pending"
        fg, bg = _STATUS_BADGE_COLORS.get(status, ("#374151", "#f3f4f6"))
        req_tag = "Required" if doc.get("required") else "Optional"
        period = escape(doc.get("period_note") or "")
        detail = escape(rec.customer_message) if rec else "Awaiting upload"

        rows_html.append(
            f"<tr>"
            f"<td><strong>{escape(doc['name'])}</strong><br>"
            f"<small style='color:#6b7280'>{req_tag}"
            f"{(' · ' + period) if period else ''}</small></td>"
            f"<td><span style='background:{bg};color:{fg};padding:3px 9px;"
            f"border-radius:999px;font-size:12px;font-weight:600'>{escape(status)}</span></td>"
            f"<td style='font-size:13px;color:#374151'>{detail}</td>"
            f"</tr>"
        )
        options_html.append(
            f"<option value='{escape(doc_id)}'>{escape(doc['name'])} ({req_tag})</option>"
        )

    banner_html = ""
    if banner_message:
        b_bg = "#fee2e2" if banner_is_error else "#d1fae5"
        b_fg = "#991b1b" if banner_is_error else "#065f46"
        banner_html = (
            f"<div style='background:{b_bg};color:{b_fg};padding:12px 16px;"
            f"border-radius:8px;margin-bottom:18px;font-size:14px'>"
            f"{escape(banner_message)}</div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>CARS24 Secure Document Upload (MVP)</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
    .card {{ max-width: 760px; margin: 0 auto; background: #fff; border-radius: 12px; padding: 28px; box-shadow: 0 2px 12px rgba(15,23,42,0.08); }}
    h1 {{ margin-top: 0; font-size: 22px; color: #0f172a; }}
    .meta {{ color: #475569; font-size: 14px; margin-bottom: 18px; }}
    .safety {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; font-size: 13px; color: #1e3a8a; border-radius: 6px; margin-bottom: 20px; }}
    table {{ width: 100%; border-collapse: collapse; margin-bottom: 22px; }}
    th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
    th {{ font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #64748b; }}
    label {{ display: block; font-size: 14px; font-weight: 600; margin-bottom: 6px; }}
    select, input[type=file] {{ width: 100%; padding: 10px; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 14px; box-sizing: border-box; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 11px 20px; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
    .hint {{ font-size: 13px; color: #64748b; margin-top: 14px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>CARS24 Secure Document Upload</h1>
    <div class="meta">
      Lender: <strong>{escape(upload_session.lender_name)}</strong> &nbsp;|&nbsp;
      Profile: <strong>{escape(upload_session.customer_category.replace('_', '-'))}</strong>
    </div>
    <div class="safety">
      <strong>Security reminder:</strong> Upload only PDF, JPG, or PNG files (max 10 MB).
      Never enter bank passwords, UPI PINs, card PINs, CVVs, or OTPs.
    </div>
    {banner_html}
    <table>
      <thead>
        <tr><th>Document</th><th>Status</th><th>Validation Feedback</th></tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    <form method="post" action="/upload/{escape(upload_session.token)}" enctype="multipart/form-data">
      <label for="doc_id">Select document to upload</label>
      <select id="doc_id" name="doc_id" required>
        {''.join(options_html)}
      </select>
      <label for="file">Choose PDF, JPG, or PNG file</label>
      <input id="file" name="file" type="file" accept=".pdf,.jpg,.jpeg,.png" required />
      <button type="submit">Upload &amp; Validate Document</button>
    </form>
    <p class="hint">
      After uploading, switch back to the voice call and ask:
      <em>"I've uploaded my document, can you check what's received and what's still pending?"</em>
    </p>
  </div>
</body>
</html>"""


def create_upload_router(
    upload_service: SecureUploadService | None = None,
) -> APIRouter:
    """Create the FastAPI router for tokenised document uploads and status checks."""
    router = APIRouter()

    def _service() -> SecureUploadService:
        return upload_service or get_upload_service()

    def _require_active_session(token: str) -> UploadSession:
        svc = _service()
        sess = svc.get_upload_session(token)
        if sess is None:
            raise HTTPException(status_code=404, detail="Upload link not found.")
        if not sess.active or sess.is_expired():
            raise HTTPException(
                status_code=410, detail="This upload link has expired or been deactivated."
            )
        if not svc.consent_service.has_active_consent(sess.session_id):
            raise HTTPException(
                status_code=403,
                detail="Customer consent is no longer active for this upload session.",
            )
        return sess

    @router.get("/upload/{token}", response_class=HTMLResponse)
    async def get_upload_page(token: str):
        sess = _require_active_session(token)
        return HTMLResponse(
            _render_upload_page(upload_session=sess, upload_service=_service())
        )

    @router.post("/upload/{token}")
    async def post_upload_document(
        request: Request,
        token: str,
        doc_id: str = Form(...),
        file: UploadFile = File(...),
    ):
        sess = _require_active_session(token)
        svc = _service()
        content = await file.read()
        try:
            record = svc.submit_document(
                token=token,
                doc_id=doc_id,
                filename=file.filename or "document.pdf",
                content=content,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        accept = request.headers.get("accept", "")
        if "application/json" in accept:
            return JSONResponse(
                {
                    "document_ref": record.document_ref,
                    "doc_id": record.doc_id,
                    "status": record.status,
                    "customer_message": record.customer_message,
                    "issues": list(record.issues),
                }
            )

        is_error = record.status in ("rejected", "human_review_required")
        banner = f"{record.doc_name}: {record.customer_message} (Ref: {record.document_ref})"
        return HTMLResponse(
            _render_upload_page(
                upload_session=sess,
                upload_service=svc,
                banner_message=banner,
                banner_is_error=is_error,
            )
        )

    @router.get("/upload/{token}/status")
    async def get_upload_status(token: str):
        sess = _require_active_session(token)
        svc = _service()
        records = svc.get_session_document_records(sess.session_id)
        return JSONResponse(
            {
                "session_id": sess.session_id,
                "lender_name": sess.lender_name,
                "documents": [
                    {
                        "doc_id": d["doc_id"],
                        "name": d["name"],
                        "required": d["required"],
                        "status": records[d["doc_id"]].status
                        if d["doc_id"] in records
                        else "upload_pending",
                        "document_ref": records[d["doc_id"]].document_ref
                        if d["doc_id"] in records
                        else None,
                        "customer_message": records[d["doc_id"]].customer_message
                        if d["doc_id"] in records
                        else None,
                    }
                    for d in sess.allowed_docs
                ],
            }
        )

    return router
