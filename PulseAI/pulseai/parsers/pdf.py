"""Shared bounded PDF parsing and allowlisted metadata fields."""

import re

RESULT = (r"atrial fibrillation|afib|sinus rhythm|poor recording|"
          r"inconclusive(?: - (?:high|low) heart rate)?|high heart rate|low heart rate")
DATE = (r"(?:[A-Za-z]{3,9} \d{1,2}, \d{4}|\d{4}-\d{2}-\d{2})"
        r"(?: (?:at )?\d{1,2}:\d{2}(?::\d{2})?(?: ?[AP]M)?(?: [+-]\d{4})?)?")


def result_label(value):
    value = value.strip()
    return value if re.fullmatch(RESULT, value, re.I) else None


def reading_date(text):
    found = re.search(rf"(?:Recorded on\s+|Recorded Date[:,]\s*|Recording date:\s*)({DATE})", text, re.I)
    return found[1] if found else None


def reported_bpm(line):
    match = re.search(r"(?<!\d)(\d{1,3})\s*bpm\b", line, re.I)
    return int(match[1]) if match and int(match[1]) > 0 else None


def reported_rate(text):
    match = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*Hz\b", text, re.I)
    return float(match[1]) if match and 100 <= float(match[1]) <= 2000 else None
