"""Shared educational copy for the dashboard and the PDF."""

from dataclasses import dataclass, replace

LIMITATION = (
    "PulseAI is an educational research tool. It classifies whole single-lead recordings, "
    "cannot identify all heart abnormalities, and cannot diagnose or rule out disease or replace professional evaluation."
)
DOMAIN = "The CNN was trained on AliveCor ECGs. Accuracy on smartwatch recordings has not been independently established."
EMERGENCY = (
    "For chest pain, severe breathing difficulty, fainting, or signs of stroke such as face drooping, "
    "arm weakness, or speech difficulty, call your local emergency number immediately. Do not wait for an ECG result."
)
SOURCES = (
    ("PhysioNet · Challenge 2017 and label definitions", "https://physionet.org/content/challenge-2017/1.0.0/"),
    ("American Heart Association · AFib and sinus rhythm", "https://www.heart.org/en/health-topics/atrial-fibrillation/what-are-the-symptoms-of-atrial-fibrillation"),
    ("American Heart Association · Emergency warning signs", "https://www.heart.org/en/health-topics/heart-failure/heart-failure-tools-resources/know-your-heart-health-numbers"),
    ("American Stroke Association · Stroke symptoms", "https://www.stroke.org/en/about-stroke/stroke-symptoms"),
    ("Apple Support · ECG and recording quality", "https://support.apple.com/en-us/120278"),
)


@dataclass(frozen=True)
class Finding:
    title: str
    explanation: str
    education: tuple[str, ...]
    characteristics: str
    meaning: str
    next_step: str
    status: str = "Experimental model analysis complete"


FINDINGS = {
    "N": Finding(
        "Normal Rhythm Pattern",
        "The model placed this recording in its normal sinus rhythm category.",
        (
            "Sinus rhythm starts when the heart’s natural pacemaker, the sinus node, sends an electrical signal. "
            "The signal spreads through the upper chambers, pauses briefly as it crosses the connection to the lower chambers, "
            "and then activates the lower chambers. This sequence helps the chambers contract in a coordinated order. "
            "An ECG measures the electrical activity associated with that sequence. The model compared the shape and timing "
            "of this ECG with short recordings labeled normal during training.",
            "A short ECG captures only the time you were recording. An intermittent rhythm change may happen before or after that window. "
            "One lead also sees electrical activity from one direction, so it provides less information than a clinical ECG with multiple leads. "
            "Even a clean-looking trace cannot show all heart problems, and the model can miss rhythms it was trained to recognize.",
        ),
        "A normal-category result gives no explanation for symptoms such as palpitations, dizziness, or breathlessness.",
        "PulseAI observed a pattern similar to its normal training examples. It cannot tell whether the same pattern continues outside this recording.",
        "No targeted rhythm irregularity was flagged in this recording. Seek professional advice if you have symptoms or concerns.",
    ),
    "A": Finding(
        "Possible Atrial Fibrillation",
        "The recording resembled ECGs labeled atrial fibrillation in the model’s training data.",
        (
            "Atrial fibrillation, or AFib, is a rhythm in which electrical activity in the heart’s upper chambers becomes disorganized. "
            "Instead of contracting in a coordinated way, those chambers can quiver. Signals then reach the lower chambers at varying intervals, "
            "which can produce an irregular heartbeat. The electrical pattern may come and go, so what appears in a short trace can vary "
            "from one recording to another.",
            "Confirmed AFib can increase the risk of stroke. Similar patterns and recording artifacts can confuse the classifier, "
            "so the original tracing needs professional review before anyone can draw a clinical conclusion.",
        ),
        "When present, symptoms can include palpitations, dizziness, fatigue, or breathlessness. Some people with confirmed AFib feel no symptoms.",
        "PulseAI observed a resemblance to the AFib category. It cannot confirm a diagnosis, assess stroke risk, or suggest treatment.",
        "Consider arranging a professional review of the original ECG to determine whether further evaluation is appropriate.",
    ),
    "O": Finding(
        "Unspecified Rhythm Pattern",
        "PulseAI classified this recording as a rhythm pattern outside its Normal and AFib categories. "
        "This can occur with different rhythm variations, but the model cannot identify which specific type is present.",
        (
            "An ECG records the electrical signals that coordinate your heartbeat. Changes in the timing or shape of these "
            "signals can occur with different rhythm variations.",
            "Some variations are harmless, while others may require medical evaluation. PulseAI cannot determine the cause "
            "or severity of the pattern from this classification alone.",
        ),
        "Some heart rhythm abnormalities may be associated with palpitations, dizziness, fatigue, or shortness of breath. "
        "However, these symptoms are not specific to this result, and some people with rhythm variations experience no noticeable symptoms.",
        "PulseAI identified a pattern that resembles recordings in its broad Other category. It cannot determine whether "
        "a particular arrhythmia is present or whether treatment is necessary.",
        "Consider having a healthcare professional review the original ECG, particularly if the finding recurs or you experience symptoms.",
    ),
    "~": Finding(
        "Unclassifiable Recording",
        "The model favored the category for recordings that are difficult to interpret.",
        (
            "An ECG depends on steady contact between the recording device and the skin. Moving during recording, a loose fit, moisture, "
            "or nearby electrical interference can distort a trace. Large shifts in the baseline, repeated flat sections, or obscured beats "
            "can make it hard to tell which changes represent the heart’s electrical activity. This category describes the model’s ability to "
            "interpret the recording. It does not show that the heart itself is abnormal.",
            "If repeating the recording is appropriate, follow the device’s instructions. Sit still, support your arms, and make sure the device "
            "has steady contact with clean, dry skin. Keep the original trace if you plan to share it.",
        ),
        "Look for steadier contact and less movement in a repeat recording. Symptoms still need their own assessment.",
        "PulseAI could not reliably identify a rhythm pattern here. The result does not establish whether the underlying rhythm is normal or abnormal.",
        "Try recording again under suitable conditions if appropriate. Seek medical advice if symptoms persist or the result remains unclear.",
        status="Analysis complete · rhythm could not be classified reliably",
    ),
}

UNAVAILABLE = Finding(
    "Independent analysis unavailable", "", (
        "The source report may show a tracing or an original device classification. Those are separate from a PulseAI model result. "
        "An ECG graph reconstructed from a PDF may omit samples or differ from the original numerical recording.",
    ), "A displayed device result is the device’s own interpretation.",
    "PulseAI did not produce an independent classification for this recording.",
    "Use the original ECG when seeking professional review. If analysis is unavailable, the source recording may still be useful to share.",
)


def interpret(label=None, reason=None):
    if reason is not None:
        return replace(FINDINGS[label] if label else UNAVAILABLE, title=UNAVAILABLE.title, explanation=reason,
                       status="No independent model result")
    return FINDINGS[label]
