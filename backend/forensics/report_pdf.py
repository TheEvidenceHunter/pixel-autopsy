"""PDF examination report (ReportLab). All dynamic text is XML-escaped."""
from __future__ import annotations

import io
import json
import os
from xml.sax.saxutils import escape

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from .. import config
from . import evidence
from .common import decode_data_uri, fit

NAVY, CYAN = colors.HexColor("#0B0F19"), colors.HexColor("#06B6D4")
VERDICT_COLOR = {"tampered": colors.HexColor("#B91C1C"), "review": colors.HexColor("#B45309"),
                 "clean": colors.HexColor("#047857")}

_ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=_ss["BodyText"], fontSize=9, leading=12)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#475569"))
MONO = ParagraphStyle("m", parent=BODY, fontName="Courier", fontSize=7.5, leading=9.5, wordWrap="CJK")
H2 = ParagraphStyle("h", parent=_ss["Heading2"], fontSize=12, textColor=NAVY, spaceBefore=10)


def _arabic_font() -> str | None:
    """A system font with Arabic glyphs (Arial on Windows/macOS, DejaVu on Linux)."""
    for path in ("C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.isfile(path):
            pdfmetrics.registerFont(TTFont("PAUnicode", path))
            return "PAUnicode"
    return None


ARABIC_FONT = _arabic_font()


def P(text, style=BODY):
    s = str(text)
    if ARABIC_FONT and any("\u0600" <= c <= "\u06ff" for c in s):
        # shape letters and reorder right-to-left; long Arabic lines may wrap imperfectly
        s = get_display(arabic_reshaper.reshape(s))
        return Paragraph(escape(s), ParagraphStyle("ar", parent=style, fontName=ARABIC_FONT, wordWrap=None))
    s = s.encode("latin-1", "backslashreplace").decode("latin-1")
    return Paragraph(escape(s), style)


def _image(uri: str, max_w: float, max_h: float) -> Image:
    arr = fit(decode_data_uri(uri), 1100)
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    h, w = arr.shape[:2]
    s = min(max_w / w, max_h / h)
    return Image(io.BytesIO(buf.tobytes()), width=w * s, height=h * s)


def _table(rows, widths, head=False):
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    style.append(("BACKGROUND", (0, 0), (-1, 0) if head else (0, -1), colors.HexColor("#F1F5F9")))
    t.setStyle(TableStyle(style))
    return t


def build(evidence_id: str) -> bytes:
    case = evidence.case_dir(evidence_id)
    path = case / "result.json"
    if not path.exists():
        raise evidence.EvidenceError("Run the analysis before exporting a report.")
    res = json.loads(path.read_text("utf-8"))
    rec, v = res["evidence"], res["verdict"]
    check = evidence.verify(evidence_id, "report generation")
    # the stored result must be the one recorded in the custody log
    logged = [e["details"]["result_sha256"] for e in evidence.read_log(evidence_id)
              if e["action"] == "ANALYSIS_COMPLETED"]
    result_ok = bool(logged) and logged[-1] == evidence.hash_file(path)[0]
    evidence.log_event(evidence_id, "REPORT_GENERATED", result_matches_log=result_ok)

    W = A4[0] - 30 * mm
    logo = config.FRONTEND_DIR / "assets" / "logo.jpg"

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 22 * mm, A4[0], 22 * mm, fill=1, stroke=0)
        if logo.exists():
            canvas.drawImage(str(logo), 15 * mm, A4[1] - 21 * mm, 20 * mm, 20 * mm)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 16)
        canvas.drawString(39 * mm, A4[1] - 11 * mm, "PIXEL AUTOPSY")
        canvas.setFillColor(CYAN)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(39 * mm, A4[1] - 16.5 * mm, "AI MEDIA FORENSICS \u2022 TAMPERING DETECTION")
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.setFont("Courier", 7)
        canvas.drawString(15 * mm, 9 * mm, f"{evidence_id}  SHA-256 {rec['sha256'][:32]}...")
        canvas.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    story = [P("Digital Media Examination Report (automated screening)", _ss["Title"])]
    banner = Table([[Paragraph(f"<font color='white'><b>{escape(v['label'])}</b><br/>Indicator score "
                               f"{v['indicator_score'] * 100:.0f}/100 (not a probability)</font>", BODY)]],
                   colWidths=[W])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), VERDICT_COLOR[v["key"]]),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story += [banner, Spacer(1, 4), *[P("- " + x) for x in v["reasons"]], P(v["caveat"], SMALL)]

    story.append(P("Chain of custody", H2))
    rows = [("Evidence ID", rec["evidence_id"]), ("Investigator", rec["investigator"]),
            ("File name", rec["file_name"]), ("Size (bytes)", rec["size_bytes"]), ("MIME type", rec["mime_type"]),
            ("Received (UTC)", rec["received_utc"]), ("Analysed (UTC)", res["analysed_utc"]),
            ("SHA-256", rec["sha256"]), ("SHA-512", rec["sha512"]),
            ("File hash at export", "MATCHES intake" if check["file_intact"] else "MISMATCH"),
            ("Custody log chain", "intact" if check["log_chain_intact"] else "BROKEN"),
            ("Stored results", "match logged hash" if result_ok else "DO NOT MATCH logged hash")]
    story.append(_table([[P(k), P(val, MONO)] for k, val in rows], [38 * mm, W - 38 * mm]))

    story.append(P("Visual analysis: original against derived maps", H2))
    original = res["original"]
    for layer in res["layers"]:
        for title, uri in layer["maps"].items():
            pair = Table([[_image(original, W / 2 - 4, 62 * mm), _image(uri, W / 2 - 4, 62 * mm)],
                          [P("Original" if res["media"] == "image" else "First key frame", SMALL), P(title, SMALL)]],
                         colWidths=[W / 2, W / 2])
            story.append(KeepTogether([pair, Spacer(1, 6)]))

    story.append(P("Findings by algorithm", H2))
    rows = [[P("Layer"), P("Result"), P("Findings")]]
    for layer in res["layers"]:
        status = (f"{layer['level'].upper()} ({layer['score']:.2f})" if layer["status"] == "ok"
                  and layer["score"] is not None else layer["status"].replace("_", " ").upper())
        rows.append([P(layer["name"]), P(status, SMALL), [P(f, SMALL) for f in layer["findings"]]])
    story.append(_table(rows, [42 * mm, 27 * mm, W - 69 * mm], head=True))

    meta = next((l["metrics"] for l in res["layers"] if l["id"] == "metadata"), {})
    if meta:
        story.append(P("Metadata and encoding", H2))
        rows = [[P(k), P(val, MONO)] for k, val in list(meta.get("exif", {}).items())[:30]]
        for tid, tbl in meta.get("jpeg", {}).get("quantization_tables", {}).items():
            rows.append([P(f"DQT {tid}"), P(" ".join(map(str, tbl)), MONO)])
        rows.append([P("SynthID"), P(meta.get("synthid", ""), SMALL)])
        story.append(_table(rows, [38 * mm, W - 38 * mm]))

    probes = [e["details"] for e in evidence.read_log(evidence_id) if e["action"] == "REGION_PROBE"]
    if probes:
        story.append(P("Regions examined by the investigator", H2))
        rows = [[P("Region (x, y, w, h)"), P("Percentile within image"), P("Examiner note")]]
        for d in probes:
            g = d["region"]
            rows.append([P(f"{g['x']}, {g['y']}, {g['w']}, {g['h']}", MONO),
                         P(", ".join(f"{k} {v['percentile']}" for k, v in d["metrics"].items()), SMALL),
                         P(d["note"] or "-", SMALL)])
        story.append(_table(rows, [42 * mm, 60 * mm, W - 102 * mm], head=True))

    refs = [e["details"] for e in evidence.read_log(evidence_id) if e["action"] == "REFERENCE_COMPARISON"]
    if refs:
        d = refs[-1]
        story.append(P("Reference comparison (latest)", H2))
        rows = [("References", len(d["references"])), ("Used for sensor noise", d["prnu_references_used"]),
                ("PCE (threshold " + str(d["pce_threshold"]) + ")", d["pce"]), ("Sensor noise result", d["prnu_result"]),
                ("Identical JPEG tables", d["identical_jpeg_tables"]), ("Same EXIF camera", d["same_exif_camera"])]
        story.append(_table([[P(k), P(val, MONO)] for k, val in rows], [55 * mm, W - 55 * mm]))
        story += [P(n, SMALL) for n in d["notes"]]
        story += [P(f"{x['file_name']}  {x['sha256']}", MONO) for x in d["references"]]

    story.append(P("Measured error rates", H2))
    if config.BENCHMARK_PATH.is_file():
        b = json.loads(config.BENCHMARK_PATH.read_text("utf-8"))
        story.append(P(f"Dataset '{b['dataset']}', files {b['files']}, run {b['run_utc']}, engine {b['engine']}. "
                       "These figures describe that dataset only.", SMALL))
        rows = [[P("Layer"), P("False positives"), P("Detection"), P("AUC"), P("n auth/manip")]]
        rows += [[P(x["layer"], SMALL), P(x["false_positive_rate"]), P(x["detection_rate"]), P(x["auc"]),
                  P(f"{x['n_authentic']}/{x['n_manipulated']}")] for x in b["layers"]]
        story.append(_table(rows, [70 * mm, 30 * mm, 25 * mm, 20 * mm, W - 145 * mm], head=True))
    else:
        story.append(P("No benchmark has been run. Error rates of this software are unknown."))

    story.append(P("Custody log", H2))
    rows = [[P("UTC"), P("Action"), P("Entry SHA-256")]]
    rows += [[P(e["timestamp_utc"], MONO), P(e["action"], SMALL), P(e["entry_sha256"], MONO)]
             for e in evidence.read_log(evidence_id)]
    story.append(_table(rows, [40 * mm, 45 * mm, W - 85 * mm], head=True))

    story.append(P("Method and limitations", H2))
    for text in (
        "Methods: JPEG error level analysis; wavelet noise-residual consistency; FFT/DCT spectral analysis; "
        "green-channel demosaicing periodicity; keypoint copy-move detection with DBSCAN and RANSAC; wavelet "
        "block noise estimation; luminance gradients (unscored); metadata, C2PA and JPEG table parsing.",
        "Thresholds are heuristic. No false-positive or false-negative rates have been established for this "
        "software. It has not been validated or accredited for evidential use. Findings must be reviewed and "
        "interpreted by a qualified examiner.",
        "Environment: " + ", ".join(f"{k} {val}" for k, val in res["environment"].items()),
    ):
        story.append(P(text))
    story += [Spacer(1, 16), P("Examiner: ______________________    Signature: ______________________    "
                               "Date: ______________")]

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, topMargin=28 * mm, bottomMargin=16 * mm, leftMargin=15 * mm,
                      rightMargin=15 * mm, title=f"Pixel Autopsy {evidence_id}").build(
        story, onFirstPage=page, onLaterPages=page)
    return out.getvalue()
