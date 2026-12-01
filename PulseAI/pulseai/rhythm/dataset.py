"""Load the versioned PhysioNet challenge archive and reference labels."""

import csv
from hashlib import sha256
import io
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from .model import LABELS
from .preprocess import preprocess

DATASET_URL = "https://physionet.org/files/challenge-2017/1.0.0/training2017.zip"


def download_archive(path):
    path = Path(path)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    partial = Path(temporary.name)
    try:
        with temporary as output, urlopen(DATASET_URL, timeout=60) as source:
            shutil.copyfileobj(source, output)
        with ZipFile(partial) as archive:
            if not any(Path(name).name == "REFERENCE.csv" for name in archive.namelist()):
                raise ValueError("The downloaded archive does not contain REFERENCE.csv.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def read_record(archive, files, name):
    """Convert MATLAB ADC counts to mV using the matching WFDB header."""
    raw = loadmat(io.BytesIO(archive.read(files[f"{name}.mat"])))["val"]
    header = archive.read(files[f"{name}.hea"]).decode("ascii").splitlines()
    rate = float(header[0].split()[2])
    fields = header[1].split()
    gain = float(fields[2].split("(")[0].split("/")[0])
    baseline = float(fields[2].split("(")[1].split(")")[0]) if "(" in fields[2] else float(fields[4])
    units = fields[2].partition("/")[2].strip()
    if raw.shape[0] != 1 or rate != 300 or gain <= 0 or units not in ("", "mV"):
        raise ValueError(f"Unsupported Challenge 2017 header for {name}.")
    return (raw[0].astype(np.float64) - baseline) / gain, rate


def load_records(path, config):
    waves, labels, identifiers, seen = [], [], [], {}
    duplicate_ids, rejected = [], {}
    with ZipFile(path) as archive:
        files = {Path(name).name: name for name in archive.namelist()}
        reference = archive.read(files["REFERENCE.csv"]).decode("utf-8-sig")
        for name, label in csv.reader(io.StringIO(reference)):
            name, label = name.strip(), label.strip()
            if label not in LABELS:
                raise ValueError(f"Unexpected reference label for {name}.")
            raw, rate = read_record(archive, files, name)
            digest = sha256(raw.astype("<f8").tobytes()).digest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Conflicting labels for an exact duplicate: {name}.")
                duplicate_ids.append(name)
                continue
            seen[digest] = label
            try:
                _, normalized = preprocess(raw, rate, config)
            except ValueError as exc:
                rejected[name] = str(exc)
                continue
            identifiers.append(name)
            waves.append(normalized)
            labels.append(LABELS.index(label))
    return waves, np.asarray(labels), identifiers, duplicate_ids, rejected
