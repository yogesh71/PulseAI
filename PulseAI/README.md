# PulseAI — ECG Rhythm Analyzer

PulseAI is a Python and Streamlit portfolio project that turns a short ECG into an interactive waveform, an experimental rhythm classification, and a two-page educational report. A PyTorch 1D CNN classifies the entire recording into one of four categories.

## Run the demo

With Python 3.12, run these commands from the project directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Choose **Try Sample ECG → Analyze ECG → Download ECG Report**. The bundled public samples are **A00006** (normal reference) and **A00027** (AFib reference). The app runs the model on your selection. No watch, API key, or dataset download is needed. The samples illustrate the workflow and were part of the previously reviewed holdout. [PhysioNet dataset and attribution](https://physionet.org/content/challenge-2017/1.0.0/)

## How it works

```text
ECG CSV → Validate units and timing → Filter and normalize → 1D CNN → Rhythm result and PDF
```

- **Raw ECG input.** Supports compatible Apple Health CSVs and generic single-lead CSVs with a voltage column such as `voltage_mv`. The app asks for a sample rate or voltage unit when absent.
- **Apple Watch PDF preview.** Shows the original Apple result and, for compatible vector PDFs, a waveform preview. Independent model analysis requires a raw CSV.
- **Shared preprocessing.** Training and inference use a 300 Hz time base and 0.5–40 Hz bandpass. The five-block CNN uses masked mean/max pooling and predicts Normal, AFib, Other, or Noisy for the recording. The bundled checkpoint runs on CPU.

## Evaluation

The checkpoint reproduced **0.707 macro F1 on 1,279 recordings** from the archived Challenge 2017 split.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 86.2% | 92.3% | 0.892 |
| AFib | 73.3% | 69.4% | 0.713 |
| Other | 82.2% | 59.0% | 0.687 |
| Noisy | 38.4% | 88.4% | 0.535 |

![Confusion matrix with reference labels as rows and predictions as columns](artifacts/confusion_matrix.png)

The model missed 34 of 111 AFib recordings and classified 101 of 368 Other recordings as Normal. Only 38 of 99 Noisy predictions matched the reference. Patient IDs were unavailable, and this holdout was inspected during development. Accuracy on Apple Watch ECGs has not been independently established. PulseAI is an educational tool and cannot diagnose or rule out heart conditions. Use a trusted local instance for personal ECGs. [Evaluation JSON](artifacts/checkpoint_evaluation.json) · [Error audit and waveform examples](docs/rhythm-audit.md)

## Reproduce and deploy

- **Test:** `python -m pytest -q`. Optional public Apple fixtures can be supplied via `PULSEAI_REAL_APPLE_PDF` and `PULSEAI_REAL_APPLE_CSV`. [Public PDF](https://github.com/ubicomplab/WatchLink/tree/main/pdf_parser) · [Public CSV](https://huggingface.co/datasets/fabriciojm/apple-ecg-examples/blob/main/ecg_2025-01-15.csv)
- **Reproduce evaluation:** `python -m pulseai.rhythm.evaluate_checkpoint`. The command downloads the public training archive when needed. Pass `--archive /path/to/training2017.zip` to reuse a copy. Training is separate via `python -m pulseai.rhythm.train --epochs 12 --seed 42 --threads 6`.
- **Deploy:** Push this directory to GitHub. In Streamlit Community Cloud, select the repository and branch, choose `app.py` as the entry point, and select Python 3.12. Use the public samples when testing a hosted instance. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
