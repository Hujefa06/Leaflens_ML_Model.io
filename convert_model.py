"""Convert a MobileNetV3 plant disease classifier to an INT8-quantized .tflite model.

Usage examples:
  # Download pre-trained ImageNet MobileNetV3Large and export full-integer INT8 TFLite:
  python convert_model.py

  # Export dynamic-range INT8 (INT8 weights + float32 I/O, XNNPACK & Web-friendly):
  python convert_model.py --quantization dynamic-int8

  # Convert a fine-tuned local .keras or .h5 model:
  python convert_model.py --model-path path/to/plant_model.keras

  # Use real calibration images for higher INT8 accuracy:
  python convert_model.py --model-path path/to/plant_model.h5 --rep-dataset-dir path/to/sample_leaves
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import tensorflow as tf

IMG_SIZE = 224
DEFAULT_LABELS_PATH = Path("assets/labels.txt")
DEFAULT_OUTPUT_PATH = Path("assets/leaf_disease_model.tflite")


def load_labels(labels_path: Path) -> list[str]:
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    labels = [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not labels:
        raise ValueError(f"Labels file is empty: {labels_path}")
    return labels


def build_pretrained_mobilenetv3(num_classes: int, variant: str) -> tf.keras.Model:
    """Download a pre-trained MobileNetV3 backbone and attach a PlantVillage head."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="leaf_image")
    backbone_cls = (
        tf.keras.applications.MobileNetV3Large
        if variant == "large"
        else tf.keras.applications.MobileNetV3Small
    )
    backbone = backbone_cls(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
        include_preprocessing=True,
    )
    backbone.trainable = False

    x = backbone(inputs, training=False)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="disease_probs"
    )(x)
    model = tf.keras.Model(
        inputs=inputs, outputs=outputs, name=f"leaflens_mobilenetv3_{variant}"
    )
    print(
        f"[INFO] Built MobileNetV3-{variant} (ImageNet weights) with {num_classes}-class head.\n"
        "       Note: Replace with a fine-tuned PlantVillage checkpoint via --model-path for production accuracy."
    )
    return model


def load_local_model(model_path: Path) -> tf.keras.Model:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    print(f"[INFO] Loading local Keras model from {model_path}...")
    return tf.keras.models.load_model(model_path, compile=False)


def representative_dataset_generator(
    rep_dir: Path | None, num_samples: int = 50
) -> Iterable[list[np.ndarray]]:
    """Yield calibration batches in [0, 255] float32 shape (1, 224, 224, 3)."""
    if rep_dir is not None and rep_dir.exists():
        image_paths = [
            p
            for p in rep_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        if image_paths:
            print(
                f"[INFO] Calibrating INT8 quantization using {min(len(image_paths), num_samples)} "
                f"images from {rep_dir}..."
            )
            for path in image_paths[:num_samples]:
                with Image.open(path) as img:
                    rgb = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                    arr = np.asarray(rgb, dtype=np.float32)[np.newaxis, ...]
                    yield [arr]
            return

    print(
        f"[INFO] Generating {num_samples} synthetic leaf-tone calibration samples "
        "for INT8 quantization..."
    )
    rng = np.random.default_rng(42)
    for _ in range(num_samples):
        # Simulate natural leaf green/yellow/brown RGB distributions in [0, 255].
        sample = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        sample[..., 0] = rng.uniform(20.0, 180.0, size=(1, IMG_SIZE, IMG_SIZE))
        sample[..., 1] = rng.uniform(60.0, 230.0, size=(1, IMG_SIZE, IMG_SIZE))
        sample[..., 2] = rng.uniform(10.0, 140.0, size=(1, IMG_SIZE, IMG_SIZE))
        yield [sample]


def convert_to_int8_tflite(
    model: tf.keras.Model,
    output_path: Path,
    quantization: str,
    rep_dir: Path | None,
    num_calibration_samples: int,
) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if quantization == "full-int8":
        converter.representative_dataset = lambda: representative_dataset_generator(
            rep_dir, num_samples=num_calibration_samples
        )
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    else:
        # Dynamic-range INT8: quantizes weights to INT8 while keeping float32 I/O.
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

    tflite_bytes = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_bytes)
    size_mb = len(tflite_bytes) / (1024 * 1024)
    print(
        f"[OK] Saved {quantization} quantized TFLite model to {output_path} ({size_mb:.2f} MB)"
    )
    return tflite_bytes


def verify_tflite_model(tflite_path: Path, expected_classes: int) -> None:
    # Standard CPU builtin kernels (matches TFLite C API without optional XNNPACK).
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    print(
        f"[VERIFY] Input tensor : shape={input_details['shape'].tolist()}, "
        f"dtype={input_details['dtype'].__name__}, "
        f"quant={input_details['quantization']}"
    )
    print(
        f"[VERIFY] Output tensor: shape={output_details['shape'].tolist()}, "
        f"dtype={output_details['dtype'].__name__}, "
        f"quant={output_details['quantization']}"
    )

    dummy_input = np.zeros(input_details["shape"], dtype=input_details["dtype"])
    interpreter.set_tensor(input_details["index"], dummy_input)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details["index"])

    if output_data.shape[-1] != expected_classes:
        raise ValueError(
            f"Model output classes ({output_data.shape[-1]}) != labels count ({expected_classes})."
        )
    print(f"[VERIFY] Smoke inference succeeded for {expected_classes} classes.")

    # Also check whether the optional default XNNPACK delegate accepts this graph.
    try:
        xnn_interp = tf.lite.Interpreter(model_path=str(tflite_path))
        xnn_interp.allocate_tensors()
        print("[VERIFY] XNNPACK delegate check: OK")
    except RuntimeError as exc:
        print(
            f"[INFO] Optional XNNPACK delegate declined full-INT8 MobileNetV3 ops ({exc}); "
            "standard CPU kernels are verified and ready."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MobileNetV3 plant disease model to INT8 TFLite."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional path to a local .h5 or .keras model file.",
    )
    parser.add_argument(
        "--variant",
        choices=("large", "small"),
        default="large",
        help="Pre-trained MobileNetV3 variant when --model-path is omitted.",
    )
    parser.add_argument(
        "--quantization",
        choices=("full-int8", "dynamic-int8"),
        default="full-int8",
        help="INT8 quantization mode (default: full-int8).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Path to class labels text file (one label per line).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the quantized .tflite file.",
    )
    parser.add_argument(
        "--rep-dataset-dir",
        type=Path,
        default=None,
        help="Optional directory of leaf images for INT8 calibration.",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=50,
        help="Number of calibration samples to use for INT8 quantization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = load_labels(args.labels)

    if args.model_path is not None:
        model = load_local_model(args.model_path)
    else:
        model = build_pretrained_mobilenetv3(
            num_classes=len(labels), variant=args.variant
        )

    convert_to_int8_tflite(
        model=model,
        output_path=args.output,
        quantization=args.quantization,
        rep_dir=args.rep_dataset_dir,
        num_calibration_samples=args.calibration_samples,
    )
    verify_tflite_model(args.output, expected_classes=len(labels))


if __name__ == "__main__":
    main()
