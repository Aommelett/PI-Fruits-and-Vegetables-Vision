"""TFLite interpreter + label helpers shared by Pi / desktop scripts."""
from __future__ import annotations

import json
from pathlib import Path

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # pragma: no cover - desktop / dev
    try:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter  # type: ignore[misc, assignment]
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            'Install a TFLite runtime: pip install "tflite-runtime" '
            '(Raspberry Pi) or `pip install tensorflow` (desktop).'
        ) from e


def load_labels(path: str | Path) -> tuple[list[str], dict[str, int]]:
    """Load ``label_to_id.json`` (label → id) and return (id_to_label list, raw mapping)."""
    p = Path(path)
    with p.open(encoding="utf-8") as f:
        label_to_id: dict[str, int] = json.load(f)
    if not label_to_id:
        return [], label_to_id
    n = max(label_to_id.values()) + 1
    id_to_label: list[str] = [""] * n
    for label, i in label_to_id.items():
        id_to_label[i] = label
    return id_to_label, label_to_id


__all__ = ["Interpreter", "load_labels"]
