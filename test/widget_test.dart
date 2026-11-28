import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:material_ui/material_ui.dart';

import 'package:leaflens/main.dart';
import 'package:leaflens/models/prediction_result.dart';
import 'package:leaflens/services/leaf_classifier.dart';

class _FakeClassifier implements PlantDiseaseClassifier {
  @override
  Future<void> initialize() async {}

  @override
  Future<PredictionResult> classifyImage(Uint8List imageBytes) async {
    return const PredictionResult(
      label: 'Tomato___Early_blight',
      confidence: 0.94,
      topPredictions: [
        ClassScore(label: 'Tomato___Early_blight', confidence: 0.94),
        ClassScore(label: 'Tomato___Late_blight', confidence: 0.04),
        ClassScore(label: 'Tomato___healthy', confidence: 0.02),
      ],
      inferenceTimeMs: 12,
    );
  }

  @override
  Future<void> dispose() async {}
}

void main() {
  testWidgets('LeafLens UI renders picker and Classify button',
      (WidgetTester tester) async {
    await tester.pumpWidget(LeafLensApp(classifier: _FakeClassifier()));

    expect(find.text('LeafLens'), findsOneWidget);
    expect(find.text('Camera'), findsOneWidget);
    expect(find.text('Gallery'), findsOneWidget);
    expect(find.text('Classify'), findsOneWidget);

    final classifyButton = tester.widget<FilledButton>(
      find.widgetWithText(FilledButton, 'Classify'),
    );
    expect(classifyButton.onPressed, isNull);
  });

  test('PredictionResult formats PlantVillage labels cleanly', () {
    const result = PredictionResult(
      label: 'Tomato___Early_blight',
      confidence: 0.875,
    );
    expect(result.displayLabel, 'Tomato — Early blight');
  });

  test('preprocessImageToTensorBuffer resizes arbitrary image to 224x224 int8',
      () {
    final sample = img.Image(width: 64, height: 48);
    for (var y = 0; y < sample.height; y++) {
      for (var x = 0; x < sample.width; x++) {
        sample.setPixelRgb(x, y, 255, 128, 0);
      }
    }
    final pngBytes = Uint8List.fromList(img.encodePng(sample));

    final buffer = preprocessImageToTensorBuffer(
      imageBytes: pngBytes,
      width: 224,
      height: 224,
      tensorType: TensorType.int8,
      quantizationParams: QuantizationParams(1.0, -128),
    );

    expect(buffer, isA<Int8List>());
    final int8 = buffer as Int8List;
    expect(int8.length, 224 * 224 * 3);
    // Pixel (255, 128, 0) with scale=1.0, zeroPoint=-128 -> (127, 0, -128).
    expect(int8[0], 127);
    expect(int8[1], 0);
    expect(int8[2], -128);
  });

  test('buildPredictionResult maps output indices to labels and sorts top-K',
      () {
    final probs = dequantizeOutputScores(
      rawOutput: [-128, 100, -100],
      quantizationParams: QuantizationParams(0.00390625, -128),
    );

    final prediction = buildPredictionResult(
      probabilities: probs,
      labels: const [
        'Apple___Apple_scab',
        'Tomato___Early_blight',
        'Potato___healthy',
      ],
      topK: 2,
      inferenceTimeMs: 18,
    );

    expect(prediction.label, 'Tomato___Early_blight');
    expect(prediction.topPredictions.length, 2);
    expect(prediction.topPredictions[1].label, 'Potato___healthy');
    expect(prediction.confidence, greaterThan(0.8));
    expect(prediction.inferenceTimeMs, 18);
  });
}
