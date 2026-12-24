"""UPI receipt PDFs.

When reportlab (+ qrcode) are installed this renders a proper A4 receipt with a
stamped UPI QR code in the bottom corner. When they are not, it writes a valid
minimal PDF containing the same details as text, so the pipeline never crashes
on a bare install. ``pypdf``/``PyPDF2`` is used for form filling when present.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from urllib.parse import quote

try:  # pragma: no cover - optional dependency
    import qrcode

    HAS_QR = True
except ImportError:  # pragma: no cover
    qrcode = None  # type: ignore[assignment]
    HAS_QR = False

try:  # pragma: no cover - optional dependency
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    HAS_REPORTLAB = True
except ImportError:  # pragma: no cover
    A4 = None  # type: ignore[assignment]
    mm = None  # type: ignore[assignment]
    ImageReader = None  # type: ignore[assignment]
    canvas = None  # type: ignore[assignment]
    HAS_REPORTLAB = False

try:  # pragma: no cover - optional dependency
    from pypdf import PdfReader, PdfWriter

    HAS_PYPDF = True
except ImportError:  # pragma: no cover - try the older import name
    try:
        from PyPDF2 import PdfReader, PdfWriter  # type: ignore[no-redef]

        HAS_PYPDF = True
    except ImportError:
        PdfReader = None  # type: ignore[assignment]
        PdfWriter = None  # type: ignore[assignment]
        HAS_PYPDF = False


def build_upi_uri(
    upi_id: str,
    payee_name: str,
    amount_inr: float,
    note: str = "OmniVoice Bill",
) -> str:
    """Build an encoded ``upi://pay`` URI with two-decimal amount."""
    amount = f"{float(amount_inr):.2f}"
    query = "&".join(
        [
            f"pa={quote(str(upi_id), safe='')}",
            f"pn={quote(str(payee_name), safe='')}",
            f"am={amount}",
            "cu=INR",
            f"tn={quote(str(note), safe='')}",
        ]
    )
    return f"upi://pay?{query}"


def _generate_qr(data: str) -> bytes | None:
    """Return a PNG for `data`, or None when qrcode/Pillow is unavailable."""
    if not HAS_QR:
        return None
    try:
        image = qrcode.make(data)  # type: ignore[union-attr]
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    except Exception:
        return None


def _wrap(text: str, width: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines or [""]


def _render_with_reportlab(
    path: Path,
    shop_name: str,
    customer: str,
    item: str,
    amount: float,
    upi_id: str,
    gst_no: str,
    upi_uri: str,
    qr_bytes: bytes | None,
) -> None:
    buffer = io.BytesIO()
    document = canvas.Canvas(buffer, pagesize=A4)  # type: ignore[arg-type]
    width, height = A4  # type: ignore[misc]
    margin = 18 * mm  # type: ignore[misc]

    y = height - margin - 6 * mm  # type: ignore[misc]
    document.setFont("Helvetica-Bold", 20)
    document.drawString(margin, y, shop_name)
    y -= 6 * mm  # type: ignore[misc]
    document.setFont("Helvetica", 10)
    document.setFillGray(0.35)
    document.drawString(margin, y, "Receipt")
    document.setFillGray(0)
    y -= 4 * mm  # type: ignore[misc]
    document.setStrokeGray(0.8)
    document.line(margin, y, width - margin, y)  # type: ignore[misc]
    y -= 8 * mm  # type: ignore[misc]

    rows = [("Customer", customer), ("Item", item), ("UPI ID", upi_id)]
    if gst_no:
        rows.append(("GST", gst_no))
    for label, value in rows:
        document.setFont("Helvetica-Bold", 11)
        document.drawString(margin, y, label)
        document.setFont("Helvetica", 11)
        document.drawString(margin + 38 * mm, y, str(value))  # type: ignore[misc]
        y -= 7 * mm  # type: ignore[misc]

    y -= 2 * mm  # type: ignore[misc]
    document.setStrokeGray(0.8)
    document.line(margin, y, width - margin, y)  # type: ignore[misc]
    y -= 12 * mm  # type: ignore[misc]

    document.setFont("Helvetica", 12)
    document.drawString(margin, y, "Amount due")
    document.setFont("Helvetica-Bold", 22)
    document.drawRightString(width - margin, y, f"INR {amount:,.2f}")
    y -= 20 * mm  # type: ignore[misc]

    qr_size = 50 * mm  # type: ignore[misc]
    if qr_bytes is not None:
        document.drawImage(
            ImageReader(io.BytesIO(qr_bytes)),  # type: ignore[arg-type]
            width - margin - qr_size,
            margin + 14 * mm,  # type: ignore[misc]
            width=qr_size,
            height=qr_size,
        )
        document.setFont("Helvetica", 9)
        document.drawCentredString(
            width - margin - qr_size + qr_size / 2,  # type: ignore[misc]
            margin + 7 * mm,  # type: ignore[misc]
            "Scan to pay",
        )

    document.setFont("Courier", 6.5)
    text_y = margin + 10 * mm  # type: ignore[misc]
    for line in _wrap(upi_uri, 70):
        document.drawString(margin, text_y, line)
        text_y -= 3.2 * mm  # type: ignore[misc]

    document.showPage()
    document.save()
    path.write_bytes(buffer.getvalue())


def _pdf_text(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _minimal_pdf(lines: list[str]) -> bytes:
    """A valid, dependency-free one-page PDF with plain Helvetica text."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    commands = ["BT /F1 11 Tf 36 790 Td 14 TL"]
    for index, line in enumerate(lines):
        prefix = "" if index == 0 else "T*"
        commands.append(f"{prefix} ({_pdf_text(line)}) Tj")
    commands.append("ET")
    content = "\n".join(commands).encode("latin-1")

    objects.append(
        b"<< /Length "
        + str(len(content)).encode("ascii")
        + b" >>\nstream\n"
        + content
        + b"\nendstream"
    )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_position = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def _receipt_lines(
    shop_name: str,
    customer: str,
    item: str,
    amount: float,
    upi_id: str,
    gst_no: str,
    upi_uri: str,
) -> list[str]:
    lines = [shop_name, "Receipt", "", f"Customer: {customer}", f"Item: {item}"]
    if gst_no:
        lines.append(f"GST: {gst_no}")
    lines.extend(
        [
            f"UPI ID: {upi_id}",
            "",
            f"Amount: INR {amount:,.2f}",
            "",
            "Pay with UPI:",
            upi_uri,
        ]
    )
    return lines


def generate_receipt_pdf(
    output_pdf: Path,
    customer: str,
    item: str,
    amount_inr: float,
    upi_id: str,
    shop_name: str = "OmniVoice Store",
    gst_no: str = "",
) -> dict:
    """Render a receipt PDF and return its path plus the UPI URI.

    Always returns ``ok: True``; a missing reportlab/qrcode falls back to a
    minimal text PDF rather than failing the caller.
    """
    output_pdf = Path(output_pdf)
    amount = float(amount_inr)
    upi_uri = build_upi_uri(upi_id, shop_name, amount)

    try:
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    if HAS_REPORTLAB:
        qr_bytes = _generate_qr(upi_uri)
        try:
            _render_with_reportlab(
                output_pdf,
                shop_name,
                customer,
                item,
                amount,
                upi_id,
                gst_no,
                upi_uri,
                qr_bytes,
            )
            return {
                "ok": True,
                "path": str(output_pdf),
                "upi_uri": upi_uri,
                "qr_stamped": qr_bytes is not None,
            }
        except Exception as exc:
            # Keep the pipeline alive, but never hide the failure: the plain
            # text PDF is a degraded artifact, not an equivalent one.
            print(
                f"omnivoice: reportlab render failed ({exc}); "
                f"wrote a minimal PDF instead",
                file=sys.stderr,
            )

    output_pdf.write_bytes(
        _minimal_pdf(
            _receipt_lines(shop_name, customer, item, amount, upi_id, gst_no, upi_uri)
        )
    )
    return {
        "ok": True,
        "path": str(output_pdf),
        "upi_uri": upi_uri,
        "qr_stamped": False,
    }


def fill_pdf_form(
    template_pdf: Path,
    output_pdf: Path,
    field_values: dict[str, str],
) -> tuple[bool, str]:
    """Fill AcroForm fields on `template_pdf` using pypdf.

    Returns (ok, message); message is empty on success.
    """
    if not HAS_PYPDF:
        return (False, "pypdf is not installed (pip install pypdf)")

    template = Path(template_pdf)
    if not template.exists():
        return (False, f"template not found: {template}")

    try:
        reader = PdfReader(str(template))
        writer = PdfWriter()
        writer.append(reader)
        writer.update_page_form_field_values(writer.pages[0], dict(field_values))
        with Path(output_pdf).open("wb") as handle:
            writer.write(handle)
        return (True, "")
    except Exception as exc:  # no form fields, bad xref, unwritable output...
        return (False, str(exc))