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

Training data is **not** in this repo (too large). Download [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) into `Dataset/fruits-360/` if you want to re-run `lightweight_cnn.ipynb`.

## Run webcam inference

From this directory (with `lcnn_fruits360.tflite` and `label_to_id.json` present):

```bash
python pi_webcam_lcnn_tflite.py
```

Use `python pi_webcam_lcnn_tflite.py --help` for resolution, device index, and headless options.

## License

After you download Fruits-360, its terms are in `Dataset/fruits-360/LICENSE` on your machine; that tree is gitignored in this repo.
