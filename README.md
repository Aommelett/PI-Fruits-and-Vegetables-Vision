# Fruits and vegetables vision (L-CNN + TFLite)

Lightweight CNN trained on Fruits-360, exported to TFLite, with a USB webcam demo for Raspberry Pi (and desktops with a camera).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # Linux / macOS

pip install -r requirements.txt
```

On a Pi with a desktop and live preview, switch OpenCV to the full GUI wheel (see the docstring in `pi_webcam_lcnn_tflite.py`).

**TFLite runtime:** `requirements.txt` installs `tflite-runtime` on Linux (Pi) and `tensorflow-cpu` elsewhere. If you prefer only `tflite-runtime` on your machine, edit the file or `pip install tflite-runtime` after removing the TensorFlow line.

## Dataset

The repository includes about **10%** of [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) under `Dataset/fruits-360/` (same `Training/` and `Test/` layout as the full set) so `lightweight_cnn.ipynb` runs without extra steps.

To **regenerate** the subset (e.g. after updating the fraction), put the full dataset in `Dataset/fruits-360-full/` and run:

```bash
python scripts/build_dataset_subset.py
```

To rebuild in place from an existing full `Dataset/fruits-360/` (this replaces `Training/` and `Test/` there—back up first):

```bash
python scripts/build_dataset_subset.py --in-place
```

Optional full copy stays local only: `Dataset/fruits-360-full/` is gitignored.

## Run webcam inference

From this directory (with `lcnn_fruits360.tflite` and `label_to_id.json` present):

```bash
python pi_webcam_lcnn_tflite.py
```

Use `python pi_webcam_lcnn_tflite.py --help` for resolution, device index, and headless options.

## License

Fruits-360’s dataset terms ship in `Dataset/fruits-360/LICENSE` in this repo when present from the upstream archive.
