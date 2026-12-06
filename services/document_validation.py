"""Document metadata, format, readability, and malware-hook validation (Phase 5).

Follows Blueprint Section 11:
- Validates file type (by extension AND magic bytes), size bounds, basic
  structural readability, and a pluggable malware-scan hook (mocked for MVP).
- Never treats passing metadata/format checks as proof of document authenticity.
- Never logs or returns raw file bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from services.document_checklist import DocumentStatus

MAX_DOCUMENT_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_DOCUMENT_SIZE_BYTES = 64  # Reject empty or trivially tiny files

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".jpg", ".jpeg", ".png"})

# Standard EICAR test string prefix for deterministic malware-hook testing
_EICAR_SIGNATURE = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE"

MalwareScanner = Callable[[bytes], tuple[bool, str]]


def default_mock_malware_scanner(content: bytes) -> tuple[bool, str]:
    """MVP malware-scan hook (flags EICAR test signature; clean otherwise)."""
    if _EICAR_SIGNATURE in content:
        return False, "Potential malware signature detected during security scan."
    return True, "clean"


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating an uploaded document file."""

    is_valid: bool
    recommended_status: DocumentStatus
    detected_mime: str
    file_size_bytes: int
    malware_status: Literal["clean", "flagged", "skipped"]
    customer_message: str
    issues: tuple[str, ...] = ()
    authenticity_disclaimer: str = (
        "Automated checks verify file format and basic readability only; "
        "final document verification is performed by the lender."
    )


def _detect_magic_type(content: bytes) -> str | None:
    """Inspect leading magic bytes to verify true file type."""
    if content.startswith(b"%PDF-"):
        return "application/pdf"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def _check_pdf_readability(content: bytes) -> tuple[bool, str | None, bool]:
    """Basic structural check for PDFs (detects encryption/password lock or truncation).

    Returns ``(is_readable, issue_message, needs_human_review)``.
    """
    if b"/Encrypt" in content:
        return (
            False,
            "This PDF appears to be password-protected. Please unlock or re-export an unprotected PDF copy, or ask a human representative for help.",
            True,
        )
    if b"%%EOF" not in content[-1024:] and b"endobj" not in content:
        return (
            False,
            "This PDF looks incomplete or corrupted. Please download it again from your bank portal and re-upload.",
            False,
        )
    return True, None, False


def _check_image_readability(content: bytes, mime: str) -> tuple[bool, str | None]:
    """Check that a JPEG/PNG image decodes cleanly and has readable resolution."""
    try:
        from io import BytesIO
        from PIL import Image

        with Image.open(BytesIO(content)) as img:
            width, height = img.size
            img.verify()
        if width < 200 or height < 200:
            return (
                False,
                "The uploaded image resolution is too low to read clearly. Please upload a clearer photo or original PDF.",
            )
        return True, None
    except Exception:
        return (
            False,
            f"The uploaded {mime.split('/')[-1].upper()} image could not be opened or appears corrupted. Please upload a clear photo or PDF.",
        )


def validate_document_file(
    *,
    filename: str,
    content: bytes,
    doc_category: str = "general",
    malware_scanner: MalwareScanner = default_mock_malware_scanner,
) -> ValidationResult:
    """Validate an uploaded customer document without storing or exposing its raw text."""
    size = len(content)
    ext = Path(filename or "").suffix.lower()

    # 1. File size checks
    if size == 0:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime="application/octet-stream",
            file_size_bytes=0,
            malware_status="skipped",
            customer_message="The uploaded file is empty. Please select the saved PDF or clear image and upload it again.",
            issues=("empty_file",),
        )
    if size > MAX_DOCUMENT_SIZE_BYTES:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime="application/octet-stream",
            file_size_bytes=size,
            malware_status="skipped",
            customer_message="The file is larger than our 10 MB upload limit. Please upload a smaller PDF or compressed copy.",
            issues=("file_too_large",),
        )

    # 2. Malware scan hook
    is_clean, scan_msg = malware_scanner(content)
    if not is_clean:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime="application/octet-stream",
            file_size_bytes=size,
            malware_status="flagged",
            customer_message=(
                "We could not accept this file because it failed our security check. "
                "Please download a fresh copy directly from your official bank app or website."
            ),
            issues=("malware_flagged", scan_msg),
        )

    # 3. Extension + magic-byte validation
    if ext not in ALLOWED_EXTENSIONS:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime="application/octet-stream",
            file_size_bytes=size,
            malware_status="clean",
            customer_message=(
                f"Files ending in '{ext or 'unknown'}' are not supported. "
                "Please upload a PDF, JPG, or PNG file."
            ),
            issues=("unsupported_extension",),
        )

    detected_mime = _detect_magic_type(content)
    if detected_mime is None:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime="application/octet-stream",
            file_size_bytes=size,
            malware_status="clean",
            customer_message=(
                "This file does not appear to be a valid PDF, JPG, or PNG document. "
                "Please download the original file again and re-upload."
            ),
            issues=("invalid_file_header",),
        )

    if ext == ".pdf" and detected_mime != "application/pdf":
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime=detected_mime,
            file_size_bytes=size,
            malware_status="clean",
            customer_message="The file extension says PDF, but its contents are not a valid PDF. Please upload the original PDF file.",
            issues=("mime_extension_mismatch",),
        )

    if size < MIN_DOCUMENT_SIZE_BYTES:
        return ValidationResult(
            is_valid=False,
            recommended_status="rejected",
            detected_mime=detected_mime,
            file_size_bytes=size,
            malware_status="clean",
            customer_message="The uploaded file looks incomplete. Please check the file and try uploading again.",
            issues=("file_too_small",),
        )

    # 4. Structural readability checks
    if detected_mime == "application/pdf":
        readable, issue_msg, needs_review = _check_pdf_readability(content)
        if not readable:
            return ValidationResult(
                is_valid=False,
                recommended_status="human_review_required" if needs_review else "rejected",
                detected_mime=detected_mime,
                file_size_bytes=size,
                malware_status="clean",
                customer_message=issue_msg or "The PDF could not be read cleanly.",
                issues=("pdf_encrypted" if needs_review else "pdf_unreadable",),
            )
    else:
        readable, issue_msg = _check_image_readability(content, detected_mime)
        if not readable:
            return ValidationResult(
                is_valid=False,
                recommended_status="rejected",
                detected_mime=detected_mime,
                file_size_bytes=size,
                malware_status="clean",
                customer_message=issue_msg or "The image could not be read clearly.",
                issues=("image_unreadable",),
            )

    # 5. All automated MVP format/readability checks passed
    extra_note = ""
    if doc_category == "banking" and detected_mime != "application/pdf":
        extra_note = " Note that some lenders prefer the original bank statement PDF rather than photos."

    return ValidationResult(
        is_valid=True,
        recommended_status="validated",
        detected_mime=detected_mime,
        file_size_bytes=size,
        malware_status="clean",
        customer_message=(
            "Your file was received and passed basic format and readability checks."
            + extra_note
        ),
        issues=(),
    )
