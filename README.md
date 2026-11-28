# LeafLens - Plant Disease Classification App

**LeafLens** is a cross-platform Flutter application that runs an on-device, INT8-quantized TensorFlow Lite (LiteRT) model for **offline plant disease detection** from leaf images. Pick a photo from your gallery or capture one with your camera, and LeafLens classifies the leaf across 38 PlantVillage crop and disease categories with confidence scores—completely offline.

---

## Features

- **100% Offline Inference:** Runs directly on-device with no internet connection or backend server required.
- **Cross-Platform:** Single Flutter codebase targeting **Android**, **Windows**, **macOS**, **Linux**, and **Web**.
- **Camera & Gallery Support:** Capture leaf photos on mobile or choose leaf images on desktop and web.
- **Top-K Predictions & Timing:** Displays the top predicted disease/healthy class, confidence percentage bar, inference latency (ms), and top-3 candidate classes.
- **Automated CI:** GitHub Actions workflow runs `flutter analyze`, `flutter test`, and builds the release Android APK on every push.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **UI Framework** | Flutter (Material 3 / `material_ui`) |
| **On-Device ML Runtime** | TensorFlow Lite / Google AI Edge LiteRT (`flutter_litert`) |
| **Image Acquisition & Preprocessing** | `image_picker`, `image` (EXIF orientation + 224×224 RGB resizing) |
| **ML Model Training / Export** | Python 3.12, TensorFlow / Keras (`MobileNetV3Large` → INT8 `.tflite`) |
| **CI/CD** | GitHub Actions (`.github/workflows/ci.yml`) |

---

## How to Run

> See [HOW_TO_RUN.md](HOW_TO_RUN.md) for a full step-by-step beginner guide, including required software and phone installation steps.

### 1. Install Dependencies
```bash
flutter pub get
```

### 2. Run on Desktop
- **Windows:**
  ```bash
  flutter run -d windows
  ```
  *(Requires **Windows Developer Mode** enabled via `start ms-settings:developers` and Visual Studio with the "Desktop development with C++" workload.)*
- **macOS:**
  ```bash
  flutter run -d macos
  ```
- **Linux:**
  ```bash
  flutter run -d linux
  ```
- **Web (Chrome):**
  ```bash
  flutter run -d chrome
  ```
- **Build Web for GitHub Pages:**
  ```bash
  flutter build web --base-href /Leaflens_ML_Model.io/
  ```
  Live site (once GitHub Pages is enabled on the `gh-pages` branch): [https://Hujefa06.github.io/Leaflens_ML_Model.io/](https://Hujefa06.github.io/Leaflens_ML_Model.io/)

### 3. Run on Android
Connect an Android device with USB debugging enabled (or start an Android emulator) and run:
```bash
flutter run -d android
```

### 4. Build the Android Release APK
```bash
flutter build apk --release
```
The compiled APK will be generated at:
```text
build/app/outputs/flutter-apk/app-release.apk
```

### 5. Run Static Analysis & Tests
```bash
flutter analyze
flutter test
```

---

## ML Model & Conversion (`convert_model.py`)

LeafLens uses a **MobileNetV3-Large** image classifier (`224×224×3` RGB input) quantized to **INT8** (`.tflite`, ~3.40 MB) and mapped to the 38 PlantVillage classes in [`assets/labels.txt`](assets/labels.txt).

> **Note:** The bundled `assets/leaf_disease_model.tflite` is exported from an ImageNet pre-trained MobileNetV3-Large backbone with a fresh 38-class PlantVillage head so the app builds and executes end-to-end out of the box. For accurate agricultural diagnostics, export your fine-tuned PlantVillage `.keras` or `.h5` checkpoint using `convert_model.py`.

### Converting a Model to INT8 `.tflite`

1. Install Python dependencies (Python 3.10–3.13 recommended for TensorFlow):
   ```bash
   pip install -r requirements.txt
   ```
2. **Option A — Export pre-trained MobileNetV3-Large (INT8):**
   ```bash
   python convert_model.py
   ```
3. **Option B — Convert your fine-tuned `.keras` or `.h5` model with calibration images:**
   ```bash
   python convert_model.py --model-path path/to/plantvillage_mobilenetv3.keras --rep-dataset-dir path/to/calibration_leaves
   ```
4. **Option C — Export dynamic-range INT8 (INT8 weights + float32 I/O):**
   ```bash
   python convert_model.py --quantization dynamic-int8
   ```

The script writes the quantized model directly to `assets/leaf_disease_model.tflite` and runs a TensorFlow Lite smoke inference check to verify tensor shapes, quantization parameters, and class count alignment with `assets/labels.txt`.

---

## Project Structure

```text
├── .github/workflows/ci.yml   # Android APK build & Flutter test CI pipeline
├── assets/
│   ├── labels.txt             # 38 PlantVillage plant disease class names
│   └── leaf_disease_model.tflite
├── lib/
│   ├── main.dart              # LeafLens Material 3 UI
│   ├── models/prediction_result.dart
│   └── services/leaf_classifier.dart  # LiteRT model loading, 224x224 preprocessing & inference
├── test/widget_test.dart      # Widget & inference preprocessing unit tests
├── convert_model.py           # MobileNetV3 -> INT8 .tflite converter
├── HOW_TO_RUN.md              # Detailed setup, APK install & GitHub guide
└── pubspec.yaml
```
