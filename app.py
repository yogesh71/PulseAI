"""PulseAI's upload, waveform inspection, rhythm analysis, and report workflow."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from pulseai.parsers.base import Recording
from pulseai.parsers.registry import detect_upload, standardize_csv
from pulseai.reporting.interpretation import DOMAIN, EMERGENCY, LIMITATION, SOURCES, interpret
from pulseai.reporting.pdf_generator import ReportGenerationError, make_report
from pulseai.rhythm.inference import classify, inspect_recording, load_checkpoint
from pulseai.rhythm.preprocess import Preprocessing
from pulseai.rhythm.uploads import UNIT_LABELS

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "artifacts/rhythm_model.pt"
SAMPLES = {
    "Normal rhythm · A00006": "sample_normal.csv",
    "Atrial fibrillation · A00027": "sample_afib.csv",
}


UPLOAD = "Upload Your ECG"
SAMPLE = "Try Sample ECG"


def clear_analysis():
    st.session_state.pop("rhythm_result", None)


def reset_recording():
    clear_analysis()
    st.session_state["recording_source"] = UPLOAD
    st.session_state["input_generation"] = st.session_state.get("input_generation", 0) + 1


@st.cache_resource
def checkpoint(path, modified_ns):
    torch.set_num_threads(2)
    return load_checkpoint(path)


def waveform(samples, rate, processed, start_seconds=0, key=None):
    figure = go.Figure(go.Scattergl(
        x=start_seconds + np.arange(len(samples)) / rate, y=samples, mode="lines",
        line={"width": 1.35},
        hovertemplate="%{x:.3f} s · %{y:.3f} mV<extra></extra>",
    ))
    figure.update_layout(
        height=355, margin={"l": 12, "r": 12, "t": 12, "b": 12}, dragmode="pan",
        uirevision=f"{key}:{processed}",
    )
    figure.update_xaxes(title="Time (seconds)")
    figure.update_yaxes(title="Voltage (mV)")
    return figure


def dashboard():
    st.set_page_config(page_title="PulseAI · ECG Rhythm Analyzer", page_icon="〰️", layout="wide")
    st.markdown("""
    <style>
    .block-container {max-width:1120px; padding-top:2.75rem; padding-bottom:3rem;}
    .pulse-hero {background:linear-gradient(115deg,#102f47,#124459 63%,#06776f);
        border-radius:20px; padding:clamp(20px,4vw,42px); margin-bottom:1.25rem; color:#d8f5f2;}
    .pulse-hero h1 {font-size:clamp(2.35rem,6vw,4.2rem); color:white; letter-spacing:-.065em; padding:0;}
    .pulse-hero h2 {font-size:clamp(1.1rem,3vw,1.65rem); color:#d1faf4; padding:.25rem 0;}
    .pulse-hero p {margin:.35rem 0 0; max-width:580px; color:#e4f1f7;}
    [data-testid="stMetric"] {background:color-mix(in srgb,currentColor 5%,transparent);
        border:1px solid color-mix(in srgb,currentColor 14%,transparent);
        border-radius:12px; padding:.65rem .8rem;}
    [data-testid="stMetricValue"] {font-size:clamp(1.05rem,2.1vw,1.75rem);}
    [data-testid="stMetricValue"] > div {white-space:normal; overflow-wrap:anywhere;}
    [data-testid="stFileUploaderDropzone"] {border:1px dashed color-mix(in srgb,currentColor 40%,transparent); border-radius:12px; min-height:6rem;}
    @media (max-width:600px) {.block-container {padding-top:2rem;}}
    </style>
    <div class="pulse-hero"><h1>PulseAI</h1><h2>ECG Rhythm Analyzer</h2>
    <p>Explore an ECG waveform and see how a trained model classifies the recording.</p></div>
    """, unsafe_allow_html=True)

    reset_slot = st.empty()
    source = st.segmented_control(
        "Recording source", [UPLOAD, SAMPLE], default=UPLOAD, key="recording_source",
        on_change=clear_analysis, label_visibility="collapsed",
    ) or UPLOAD
    generation = st.session_state.get("input_generation", 0)
    sample_name = None
    with st.container(border=True):
        st.subheader(source)
        if source == SAMPLE:
            sample_name = st.selectbox(
                "Demonstration recording", list(SAMPLES), key=f"sample_{generation}", on_change=clear_analysis,
            )
            content = (ROOT / "samples" / SAMPLES[sample_name]).read_bytes()
            st.caption("Sample names use the dataset’s reference labels. PulseAI generates its own prediction when you select Analyze ECG.")
        else:
            upload = st.file_uploader(
                "Drop an ECG CSV or Apple Watch PDF here", type=["csv", "pdf"],
                key=f"ecg_upload_{generation}", on_change=clear_analysis,
            )
            content = upload.getvalue() if upload is not None else None
            st.caption("Raw ECG CSVs support AI analysis. Compatible Apple Watch PDFs show the original device result and a waveform preview.")
            with st.expander("How to Export Your ECG"):
                st.markdown("**Apple Health CSV.** On your iPhone, open Health, tap your profile, and choose **Export All Health Data**. Unzip the export locally and upload one recording from the `electrocardiograms` folder. Keep the full archive private.")
                st.markdown("**Apple Watch PDF.** In Health, open **Heart → Electrocardiograms**, select the recording, and choose **Export a PDF for Your Doctor**.")
                st.markdown("**Generic ECG CSV.** Include one voltage column such as `voltage_mv` and, if available, evenly spaced timestamps. Use the device’s documented rate and unit if PulseAI asks for them. Use a trusted local instance for personal ECGs.")
    with st.expander("About the Model"):
        st.write(DOMAIN + " " + LIMITATION)
        st.write("The model uses four Challenge 2017 labels: Normal, AFib, Other, and Noisy. It runs locally in the app’s Python process and does not send recordings to an external AI service.")
        st.info(EMERGENCY)
    if content is None:
        st.session_state.pop("rhythm_result", None)
        return

    file_id = sha256(content).hexdigest()
    input_key = f"{generation}_{source}_{file_id}"
    model, config, revision = None, Preprocessing(), None
    try:
        parsed = detect_upload(content)
        if isinstance(parsed, Recording):
            recording = parsed
        else:
            rate = parsed.rate
            if rate is None:
                rate = st.number_input("Sampling frequency (Hz)", min_value=100., max_value=2000.,
                                       value=None, placeholder="Enter the rate stated by the device",
                                       key=f"rate_{input_key}", on_change=clear_analysis)
            unit = parsed.unit
            if unit is None:
                unit = st.selectbox("Voltage unit", list(UNIT_LABELS), format_func=UNIT_LABELS.get, index=None,
                                        key=f"unit_{input_key}", on_change=clear_analysis)
            if rate is None or unit is None:
                st.session_state.pop("rhythm_result", None)
                st.info("Enter the missing settings to preview the waveform.")
                return
            recording = standardize_csv(parsed, content, rate, unit)
            if sample_name:
                recording = replace(recording, manufacturer="AliveCor", method="Public demonstration ECG")

        inspection = None
        if recording.can_analyze:
            try:
                revision = WEIGHTS.stat().st_mtime_ns
                model, config = checkpoint(str(WEIGHTS), revision)
            except (ValueError, RuntimeError, TypeError, KeyError, AttributeError, OSError, EOFError, pickle.UnpicklingError):
                pass
            with st.spinner("Preparing the ECG waveform…"):
                inspection = inspect_recording(recording.samples_mv, recording.rate, config)
    except (ValueError, OSError) as exc:
        st.session_state.pop("rhythm_result", None)
        st.error(f"Could not open the recording. {exc}")
        return

    include_date = bool(recording.recorded_at and st.checkbox("Show the recording date and include it in the PDF", key=f"date_{input_key}"))
    source_info = [recording.manufacturer, recording.model]
    if include_date:
        source_info.append(recording.recorded_at)
    st.caption(" · ".join(filter(None, (*source_info, recording.method))))
    st.subheader("ECG Waveform")
    if inspection:
        quality = inspection.quality
    else:
        quality = "PDF preview only" if recording.samples_mv is not None else "Waveform unavailable"
    columns = st.columns(4 if inspection and inspection.heart_rate is not None else 3)
    columns[0].metric("Duration", f"{recording.duration:.1f} s" if recording.duration is not None else "Unavailable")
    columns[1].metric("Sample rate", f"{recording.rate:g} Hz" if recording.rate is not None else "Unavailable")
    columns[2].metric("Signal quality", quality)
    if len(columns) == 4:
        columns[3].metric("Estimated heart rate", f"{inspection.heart_rate:.0f} bpm")
    warnings = (*recording.warnings, *(inspection.warnings if inspection else ()))
    key = (input_key, recording.rate, recording.scaling, revision)
    if recording.samples_mv is not None:
        processed = bool(inspection and st.radio("Waveform", ["Original", "Processed"], horizontal=True) == "Processed")
        if recording.source == "PDF":
            st.caption("Calibrated PDF preview. The time axis preserves any missing portion at the start.")
        plot = waveform(inspection.filtered if processed else recording.samples_mv,
                        inspection.rate if processed else recording.rate, processed, recording.start_seconds, key)
        if recording.source == "PDF" and recording.duration:
            plot.update_xaxes(range=[0, recording.duration])
        st.plotly_chart(plot, config={"scrollZoom": True, "displaylogo": False})
    elif recording.source == "PDF":
        st.caption("No validated waveform preview is available for this PDF layout.")

    st.subheader("AI Rhythm Analysis")
    if recording.device_result:
        st.write(f"**Original Apple Watch result:** {recording.device_result}")
    if recording.device_bpm is not None:
        st.caption(f"Apple-reported average: {recording.device_bpm} bpm")

    previous = st.session_state.get("rhythm_result")
    if previous is not None and previous[0] != key:
        st.session_state.pop("rhythm_result")
        previous = None
    finding = previous[1] if previous else None
    if recording.inference_block:
        finding = interpret(reason=recording.inference_block)
    elif inspection.quality == "Insufficient signal":
        finding = interpret("~", reason="The recording has too little sustained waveform variation to analyze.")
    elif model is None:
        finding = interpret(reason="The trained model is unavailable. The waveform viewer can still be used.")
    else:
        if recording.duration > config.max_seconds:
            st.caption(f"Classification uses the first {config.max_seconds:g} seconds. The waveform shows the complete recording.")
        if st.button("Analyze ECG", type="primary"):
            try:
                with st.spinner("Analyzing ECG…"):
                    label, _ = classify(model, inspection)
                finding = interpret(label)
            except (ValueError, RuntimeError):
                finding = interpret(reason="The model could not complete this analysis.")
            st.session_state["rhythm_result"] = (key, finding)
    if finding is None:
        for warning in warnings:
            st.warning(warning)
        st.caption("Select Analyze ECG to run the model.")
        return
    reset_slot.button("Upload New ECG", type="primary", on_click=reset_recording)
    st.subheader("ECG Report")
    with st.container(border=True):
        st.markdown("#### Your ECG Result")
        st.markdown(f"### {finding.title}")
        st.caption(finding.status)
        st.write(finding.explanation)
        for warning in warnings:
            st.warning(warning)
        st.caption(LIMITATION)
    with st.container(border=True):
        st.markdown("#### Understanding Your Result")
        for paragraph in finding.education:
            st.write(paragraph)
        st.markdown("**General Symptoms and Characteristics**")
        st.write(finding.characteristics)
        st.markdown("#### What This Means for You")
        st.write(finding.meaning)
        st.markdown("#### Suggested Next Steps")
        st.write(finding.next_step)
        st.warning(EMERGENCY)
        with st.expander("Sources and limitations"):
            st.write(DOMAIN + " " + LIMITATION)
            for name, url in SOURCES:
                st.markdown(f"[{name}]({url})")
    try:
        report = make_report(recording, finding, quality, inspection, include_date=include_date,
                             analyzed_seconds=config.max_seconds if inspection else None)
    except ReportGenerationError:
        st.warning("The finding is available above. PDF generation failed.")
    else:
        st.download_button("Download ECG Report", report, file_name="pulseai-ecg-report.pdf",
                           mime="application/pdf", on_click="ignore")


if __name__ == "__main__":
    dashboard()
