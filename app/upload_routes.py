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

    @router.get("/demo", response_class=HTMLResponse)
    async def get_demo_companion_ui():
        """Voice UI wrapper that embeds /client and surfaces the live PDF upload link."""
        return HTMLResponse(
            """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>CARS24 AI Financing Voice Agent</title>
  <style>
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; height: 100%; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; overflow: hidden; }
    .shell { display: flex; flex-direction: column; height: 100vh; }
    .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 18px; background: #1e293b; border-bottom: 1px solid #334155; }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
    .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #2563eb; color: #fff; font-weight: 600; }
    .upload-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .waiting { font-size: 13px; color: #cbd5e1; background: #0f172a; padding: 7px 12px; border-radius: 8px; border: 1px solid #334155; }
    .btn { display: inline-flex; align-items: center; gap: 6px; padding: 7px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; text-decoration: none; cursor: pointer; border: none; }
    .btn-primary { background: #16a34a; color: #fff; }
    .btn-primary:hover { background: #15803d; }
    .btn-secondary { background: #334155; color: #f8fafc; }
    .btn-secondary:hover { background: #475569; }
    .status-strip { display: none; padding: 6px 18px; background: #0f172a; border-bottom: 1px solid #1e293b; font-size: 12px; color: #cbd5e1; gap: 8px; flex-wrap: wrap; align-items: center; }
    .doc-badge { padding: 3px 9px; border-radius: 999px; font-weight: 600; font-size: 11px; }
    .doc-validated { background: #064e3b; color: #6ee7b7; }
    .doc-rejected { background: #7f1d1d; color: #fca5a5; }
    .doc-pending { background: #1e293b; color: #94a3b8; }
    iframe { flex: 1; width: 100%; border: none; background: #fff; }
  </style>
</head>
<body>
  <div class="shell">
    <div class="topbar">
      <div class="brand">
        <span>Cars Twenty Four · AI Financing Voice Agent</span>
        <span class="pill">LIVE</span>
      </div>
      <div class="upload-bar" id="uploadBar">
        <span class="waiting" id="uploadWaiting">📄 Say "send me the upload link" on the call — your PDF upload button will appear here</span>
        <a id="uploadBtn" class="btn btn-primary" href="#" target="_blank" rel="noopener" style="display:none">📄 Open PDF Upload Portal</a>
        <button id="copyBtn" class="btn btn-secondary" type="button" style="display:none">Copy Link</button>
        <a class="btn btn-secondary" href="/traces" target="_blank" rel="noopener">Traces</a>
      </div>
    </div>
    <div class="status-strip" id="statusStrip"></div>
    <iframe src="/client" allow="microphone; autoplay; camera; clipboard-write"></iframe>
  </div>
  <script>
    let currentUploadUrl = null;
    const uploadWaiting = document.getElementById('uploadWaiting');
    const uploadBtn = document.getElementById('uploadBtn');
    const copyBtn = document.getElementById('copyBtn');
    const statusStrip = document.getElementById('statusStrip');

    copyBtn.addEventListener('click', async () => {
      if (!currentUploadUrl) return;
      try {
        await navigator.clipboard.writeText(currentUploadUrl);
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy Link'; }, 1800);
      } catch (_) {}
    });

    async function pollUploadLink() {
      try {
        const res = await fetch('/upload/latest', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        if (data.active && data.upload_url) {
          currentUploadUrl = data.upload_url;
          uploadBtn.href = data.upload_url;
          uploadBtn.style.display = 'inline-flex';
          copyBtn.style.display = 'inline-flex';
          uploadWaiting.style.display = 'none';

          if (Array.isArray(data.documents) && data.documents.length > 0) {
            statusStrip.style.display = 'flex';
            statusStrip.innerHTML = '<strong>Documents:</strong> ' + data.documents.map(d => {
              const cls = d.status === 'validated' ? 'doc-validated'
                : (d.status === 'rejected' ? 'doc-rejected' : 'doc-pending');
              const icon = d.status === 'validated' ? '✓' : (d.status === 'rejected' ? '✗' : '•');
              return `<span class="doc-badge ${cls}">${icon} ${d.name}: ${d.status}</span>`;
            }).join(' ');
          }
        } else {
          currentUploadUrl = null;
          uploadBtn.style.display = 'none';
          copyBtn.style.display = 'none';
          uploadWaiting.style.display = 'inline-block';
          statusStrip.style.display = 'none';
        }
      } catch (_) {}
    }
    pollUploadLink();
    setInterval(pollUploadLink, 2000);
  </script>
</body>
</html>"""
        )

    @router.get("/upload/latest")
    async def get_latest_upload_link(request: Request):
        """Return the latest active consented upload link using the request's public host."""
        svc = _service()
        sess = svc.get_latest_active_session()
        if sess is None:
            return JSONResponse({"active": False, "upload_url": None, "documents": []})

        forwarded_proto = request.headers.get("x-forwarded-proto")
        scheme = forwarded_proto.split(",")[0].strip() if forwarded_proto else request.url.scheme
        host = request.headers.get("host") or request.url.netloc
        public_url = f"{scheme}://{host}/upload/{sess.token}"

        records = svc.get_session_document_records(sess.session_id)
        return JSONResponse(
            {
                "active": True,
                "session_id": sess.session_id,
                "token": sess.token,
                "upload_url": public_url,
                "documents": [
                    {
                        "doc_id": d["doc_id"],
                        "name": d["name"],
                        "status": records[d["doc_id"]].status
                        if d["doc_id"] in records
                        else "upload_pending",
                    }
                    for d in sess.allowed_docs
                ],
            }
        )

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
