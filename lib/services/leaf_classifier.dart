import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_litert/flutter_litert.dart';
import 'package:image/image.dart' as img;

import '../models/prediction_result.dart';

/// On-device plant disease classifier powered by LiteRT / TensorFlow Lite.
class TFLiteLeafClassifier implements PlantDiseaseClassifier {
  TFLiteLeafClassifier({
    this.modelAssetPath = 'assets/leaf_disease_model.tflite',
    this.labelsAssetPath = 'assets/labels.txt',
    this.topK = 3,
  });

  final String modelAssetPath;
  final String labelsAssetPath;
  final int topK;

  Interpreter? _interpreter;
  List<String> _labels = const [];
  bool _initialized = false;

  @override
  Future<void> initialize() async {
    if (_initialized) return;

    if (kIsWeb) {
      await initializeWeb();
    }

    final rawLabels = await rootBundle.loadString(labelsAssetPath);
    _labels = rawLabels
        .split(RegExp(r'\r?\n'))
        .map((line) => line.trim())
        .where((line) => line.isNotEmpty)
        .toList(growable: false);

    if (_labels.isEmpty) {
      throw StateError('Labels asset "$labelsAssetPath" contains no classes.');
    }

        final options = InterpreterOptions();
    if (kIsWeb) {
      options.useXNNPACK = false; // Disables the crashing runtime for Chrome
    }
    _interpreter = await Interpreter.fromAsset(modelAssetPath, options: options);
    _initialized = true;
  }

  @override
  Future<PredictionResult> classifyImage(Uint8List imageBytes) async {
    await initialize();
    final interpreter = _interpreter!;

    final inputTensor = interpreter.getInputTensor(0);
    final outputTensor = interpreter.getOutputTensor(0);

    final inputShape = inputTensor.shape;
    if (inputShape.length != 4 || inputShape[3] != 3) {
      throw StateError(
        'Expected 4D NHWC RGB input tensor, got shape $inputShape.',
      );
    }

    final height = inputShape[1] > 0 ? inputShape[1] : 224;
    final width = inputShape[2] > 0 ? inputShape[2] : 224;

    final inputBuffer = preprocessImageToTensorBuffer(
      imageBytes: imageBytes,
      width: width,
      height: height,
      tensorType: inputTensor.type,
      quantizationParams: inputTensor.params,
    );

    final numClasses = outputTensor.shape.last;
    final stopwatch = Stopwatch()..start();

    final List<double> probabilities;
    if (outputTensor.type == TensorType.int8 ||
        outputTensor.type == TensorType.uint8) {
      final output = List.generate(1, (_) => List<int>.filled(numClasses, 0));
      interpreter.run(inputBuffer, output);
      stopwatch.stop();
      probabilities = dequantizeOutputScores(
        rawOutput: output.first,
        quantizationParams: outputTensor.params,
      );
    } else if (outputTensor.type == TensorType.float32) {
      final output = List.generate(
        1,
        (_) => List<double>.filled(numClasses, 0.0),
      );
      interpreter.run(inputBuffer, output);
      stopwatch.stop();
      probabilities = normalizeProbabilities(output.first);
    } else {
      stopwatch.stop();
      throw UnsupportedError(
        'Unsupported output tensor type: ${outputTensor.type}',
      );
    }

    return buildPredictionResult(
      probabilities: probabilities,
      labels: _labels,
      topK: topK,
      inferenceTimeMs: stopwatch.elapsedMilliseconds,
    );
  }

  @override
  Future<void> dispose() async {
    _interpreter?.close();
    _interpreter = null;
    _initialized = false;
  }
}

/// Decodes [imageBytes], applies EXIF orientation, resizes to [width]x[height],
/// and packs RGB pixels into the typed buffer expected by [tensorType].
Object preprocessImageToTensorBuffer({
  required Uint8List imageBytes,
  int width = 224,
  int height = 224,
  required TensorType tensorType,
  required QuantizationParams quantizationParams,
}) {
  final decoded = img.decodeImage(imageBytes);
  if (decoded == null) {
    throw ArgumentError('Unable to decode the selected image.');
  }

  final oriented = img.bakeOrientation(decoded);
  final resized = img.copyResize(
    oriented,
    width: width,
    height: height,
    interpolation: img.Interpolation.linear,
  );

  final elementCount = height * width * 3;
  final scale = quantizationParams.scale == 0.0 ? 1.0 : quantizationParams.scale;
  final zeroPoint = quantizationParams.zeroPoint;

  switch (tensorType) {
    case TensorType.int8:
      final buffer = Int8List(elementCount);
      var offset = 0;
      for (var y = 0; y < height; y++) {
        for (var x = 0; x < width; x++) {
          final pixel = resized.getPixel(x, y);
          buffer[offset++] = _quantizeChannel(pixel.r, scale, zeroPoint, -128, 127);
          buffer[offset++] = _quantizeChannel(pixel.g, scale, zeroPoint, -128, 127);
          buffer[offset++] = _quantizeChannel(pixel.b, scale, zeroPoint, -128, 127);
        }
      }
      return buffer;

    case TensorType.uint8:
      final buffer = Uint8List(elementCount);
      final isIdentityQuant = scale == 1.0 && zeroPoint == 0;
      var offset = 0;
      for (var y = 0; y < height; y++) {
        for (var x = 0; x < width; x++) {
          final pixel = resized.getPixel(x, y);
          if (isIdentityQuant) {
            buffer[offset++] = pixel.r.toInt().clamp(0, 255);
            buffer[offset++] = pixel.g.toInt().clamp(0, 255);
            buffer[offset++] = pixel.b.toInt().clamp(0, 255);
          } else {
            buffer[offset++] = _quantizeChannel(pixel.r, scale, zeroPoint, 0, 255);
            buffer[offset++] = _quantizeChannel(pixel.g, scale, zeroPoint, 0, 255);
            buffer[offset++] = _quantizeChannel(pixel.b, scale, zeroPoint, 0, 255);
          }
        }
      }
      return buffer;

        case TensorType.float32:
      final buffer = Float32List(elementCount);
      var offset = 0;
      for (var y = 0; y < height; y++) {
        for (var x = 0; x < width; x++) {
          final pixel = resized.getPixel(x, y);
          // FIX: Normalize RGB values to 0.0 - 1.0 for the web model
          buffer[offset++] = pixel.r.toDouble() / 255.0;
          buffer[offset++] = pixel.g.toDouble() / 255.0;
          buffer[offset++] = pixel.b.toDouble() / 255.0;
        }
      }
      return buffer;

    default:
      throw UnsupportedError('Unsupported input tensor type: $tensorType');
  }
}

int _quantizeChannel(
  num value,
  double scale,
  int zeroPoint,
  int minVal,
  int maxVal,
) {
  return ((value.toDouble() / scale).round() + zeroPoint).clamp(minVal, maxVal);
}

/// Dequantizes integer output tensor values and normalizes them into [0, 1] probabilities.
List<double> dequantizeOutputScores({
  required List<int> rawOutput,
  required QuantizationParams quantizationParams,
}) {
  final scale = quantizationParams.scale == 0.0 ? 1.0 : quantizationParams.scale;
  final zeroPoint = quantizationParams.zeroPoint;
  final dequantized = rawOutput
      .map((q) => (q - zeroPoint) * scale)
      .toList(growable: false);
  return normalizeProbabilities(dequantized);
}

/// Ensures scores represent a valid probability distribution summing to 1.0.
List<double> normalizeProbabilities(List<double> scores) {
  if (scores.isEmpty) return const [];

  final allNonNegative = scores.every((s) => s >= 0.0 && s <= 1.0);
  final sum = scores.fold<double>(0.0, (a, b) => a + b);
  if (allNonNegative && (sum - 1.0).abs() < 0.05 && sum > 0.0) {
    return scores.map((s) => s / sum).toList(growable: false);
  }

  final maxLogit = scores.reduce(math.max);
  final exps = scores.map((s) => math.exp(s - maxLogit)).toList(growable: false);
  final expSum = exps.fold<double>(0.0, (a, b) => a + b);
  if (expSum == 0.0) {
    final uniform = 1.0 / scores.length;
    return List<double>.filled(scores.length, uniform);
  }
  return exps.map((e) => e / expSum).toList(growable: false);
}

/// Maps output probability indices to class [labels] and extracts top-[topK] matches.
PredictionResult buildPredictionResult({
  required List<double> probabilities,
  required List<String> labels,
  int topK = 3,
  int? inferenceTimeMs,
}) {
  if (probabilities.isEmpty) {
    throw StateError('Model produced an empty output tensor.');
  }

  final scored = List<ClassScore>.generate(probabilities.length, (i) {
    final label = i < labels.length ? labels[i] : 'Class #$i';
    return ClassScore(label: label, confidence: probabilities[i]);
  })..sort((a, b) => b.confidence.compareTo(a.confidence));

  final top = scored.first;
  final candidates = scored.take(math.min(topK, scored.length)).toList();

  return PredictionResult(
    label: top.label,
    confidence: top.confidence,
    topPredictions: candidates,
    inferenceTimeMs: inferenceTimeMs,
  );
}
