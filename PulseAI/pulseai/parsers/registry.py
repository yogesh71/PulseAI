"""Identify uploads from their contents and route to format-specific parsers."""

from io import BytesIO

import pdfplumber

from pulseai.rhythm.uploads import read_upload
from . import apple_watch
from .base import MAX_UPLOAD_BYTES, Recording

class UnsupportedPDF(ValueError):
    """A sanitized error that can be displayed to the uploader."""


def parse_document(content):
    try:
        with pdfplumber.open(BytesIO(content)) as document:
            if document.doc.encryption or len(document.pages) != 1:
                raise UnsupportedPDF("Upload one unencrypted, single-page ECG report.")
            page = document.pages[0]
            if not 150 <= page.width <= 1500 or not 150 <= page.height <= 1500:
                raise UnsupportedPDF("This PDF has an unsupported page size.")
            text = page.extract_text() or ""
            if not apple_watch.matches_pdf(text):
                raise UnsupportedPDF("This PDF does not match a supported Apple Watch ECG report. Upload an Apple Watch ECG PDF or a waveform CSV.")
            return apple_watch.parse_pdf(page, text)
    except UnsupportedPDF:
        raise
    except Exception:
        # PDF library exceptions may contain private document text.
        raise ValueError("The PDF could not be read. Use the original unencrypted device export or a waveform CSV.") from None


def detect_upload(content):
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose a nonempty ECG file no larger than 16 MB.")
    is_pdf = content.lstrip().startswith(b"%PDF-")
    if is_pdf:
        return parse_document(content)
    return read_upload(content)


def standardize_csv(upload, content, rate, unit):
    supplied = upload.unit or unit
    metadata = apple_watch.csv_metadata(content) if upload.apple else {
        "scaling": f"{supplied} converted to mV ({'CSV header' if upload.unit else 'user supplied'})",
    }
    warnings = []
    if upload.rate is None:
        warnings.append("Sampling frequency was entered manually.")
    if upload.timestamps_aligned:
        warnings.append("Small timestamp variations were aligned to a uniform grid.")
    return Recording("CSV", "Raw waveform CSV", **metadata, duration=len(upload.samples) / rate,
                     rate=rate, samples_mv=upload.millivolts(unit), warnings=tuple(warnings))
