"""Render the educational ECG report in memory."""

from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.platypus.doctemplate import LayoutError

from .interpretation import DOMAIN, EMERGENCY, LIMITATION, SOURCES

INK = HexColor("#12304A")
TEAL = HexColor("#007F77")
MUTED = HexColor("#496279")
BORDER = HexColor("#D8E5ED")


class ReportGenerationError(RuntimeError):
    """The report could not be rendered."""


def waveform_plot(samples, rate, offset=0, full_duration=None):
    height, width = 152, 490
    left, bottom, inner_w, inner_h = 44, 26, 426, 108
    graphic = Drawing(width, height)
    low, high = float(samples.min()), float(samples.max())
    spread = max(high - low, 1e-8)
    duration = full_duration or (len(samples) - 1) / rate
    for step in range(5):
        x = left + inner_w * step / 4
        graphic.add(Line(x, bottom, x, bottom + inner_h, strokeColor=BORDER))
        graphic.add(String(x, 12, f"{duration * step / 4:.1f}", textAnchor="middle", fontSize=8, fillColor=MUTED))
    for step in range(3):
        y = bottom + inner_h * step / 2
        graphic.add(Line(left, y, left + inner_w, y, strokeColor=BORDER))
        graphic.add(String(left - 4, y - 3, f"{low + spread * step / 2:.3g}",
                           textAnchor="end", fontSize=8, fillColor=MUTED))
    graphic.add(String(2, 142, "mV", fontSize=8, fillColor=MUTED))
    graphic.add(String(left + inner_w / 2, 0, "Time (seconds)", textAnchor="middle", fontSize=8, fillColor=MUTED))
    # Keep each time bin's extrema in temporal order so brief spikes stay visible.
    indices = []
    for group in np.array_split(np.arange(len(samples)), min(len(samples), 850)):
        values = samples[group]
        indices.extend(sorted({group[values.argmin()], group[values.argmax()]}))
    points = [(left + inner_w * (offset + i / rate) / duration, bottom + inner_h * (samples[i] - low) / spread)
              for i in indices]
    graphic.add(PolyLine(points, strokeColor=TEAL, strokeWidth=0.55))
    return graphic


def make_report(recording, finding, quality, inspection=None, include_date=False, analyzed_seconds=None):
    output = BytesIO()
    title = ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=INK)
    section = ParagraphStyle("Section", fontName="Helvetica-Bold", fontSize=13, leading=17,
                             textColor=TEAL, spaceBefore=12, spaceAfter=5)
    result = ParagraphStyle("Result", fontName="Helvetica-Bold", fontSize=16, leading=20,
                            textColor=INK, spaceAfter=5)
    body = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=14, textColor=INK, spaceAfter=6)
    small = ParagraphStyle("Small", parent=body, fontSize=9, leading=12, textColor=MUTED, spaceAfter=4)

    def para(text, style=body):
        return Paragraph(escape(text), style)

    def page_footer(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(MUTED)
        canvas.drawString(55, 24, "PulseAI  /  Educational ECG report")
        canvas.drawRightString(557, 24, f"Page {doc.page}")

    fields = [
        ("Source", " · ".join(filter(None, (recording.manufacturer, recording.model, recording.method)))),
        ("Duration", f"{recording.duration:.1f} s" if recording.duration is not None else "Unavailable"),
        ("Sampling frequency", f"{recording.rate:g} Hz" if recording.rate is not None else "Unavailable"),
        ("Signal quality", quality),
    ]
    if inspection and inspection.heart_rate is not None:
        fields.append(("PulseAI estimated heart rate", f"{inspection.heart_rate:.0f} bpm"))
    if recording.device_bpm is not None:
        fields.append(("Device-reported average", f"{recording.device_bpm} bpm"))
    if include_date and recording.recorded_at:
        fields.append(("Recorded at", recording.recorded_at))
    table = Table([[para(key, small), para(value, small)] for key, value in fields],
                  colWidths=[166, 324], hAlign="LEFT")
    table.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), .35, BORDER),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    result_card = Table(
        [[[
            para("Your ECG Result", section),
            para(finding.title, result),
            para(finding.status, small),
            para(finding.explanation),
        ]]], colWidths=[490], hAlign="LEFT",
    )
    result_card.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), HexColor("#EEF7FA")),
        ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    elements = [para("PulseAI", title), para("ECG Rhythm Analyzer · Educational report", small), Spacer(1, 8),
                result_card, Spacer(1, 8)]
    if recording.device_result:
        elements.append(para(f"Original Apple Watch result: {recording.device_result}", small))
    for message in (*recording.warnings, *(inspection.warnings if inspection else ())):
        elements.append(para(message, small))
    elements.extend([para(LIMITATION, small), para("Understanding Your Result", section)])
    elements.extend(para(paragraph) for paragraph in finding.education)
    elements.extend([para("General Symptoms and Characteristics", section), para(finding.characteristics),
                     para("What This Means for You", section), para(finding.meaning),
                     para("Suggested Next Steps", section), para(finding.next_step),
                     para(EMERGENCY, small), PageBreak(),
                     para("ECG Recording Details", section), table, Spacer(1, 8)])
    if recording.samples_mv is not None:
        heading = "Apple Watch PDF waveform preview" if recording.source == "PDF" else "ECG waveform"
        elements.extend([para(heading, small), waveform_plot(recording.samples_mv, recording.rate,
                                                               recording.start_seconds, recording.duration)])
    else:
        elements.append(para("A verified waveform preview is unavailable.", small))
    if analyzed_seconds and recording.duration and recording.duration > analyzed_seconds:
        elements.append(para(f"Analysis used the first {analyzed_seconds:g} seconds. The plot shows the available recording.", small))
    elements.extend([para("Sources and Model Limitations", section), para(DOMAIN, small)])
    for name, url in SOURCES:
        elements.append(Paragraph(f'<link href="{escape(url)}" color="#007F77">{escape(name)}</link>', small))
    try:
        SimpleDocTemplate(output, pagesize=(612, 792), leftMargin=55, rightMargin=55, topMargin=31,
                          bottomMargin=42, title="PulseAI educational ECG report", author="PulseAI").build(
            elements, onFirstPage=page_footer, onLaterPages=page_footer)
    except (LayoutError, OSError, ValueError) as exc:
        raise ReportGenerationError("PulseAI could not render this PDF.") from exc
    return output.getvalue()
