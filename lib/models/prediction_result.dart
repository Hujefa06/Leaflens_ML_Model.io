import 'dart:typed_data';

/// Represents a single predicted plant disease class and its confidence score.
class PredictionResult {
  const PredictionResult({
    required this.label,
    required this.confidence,
    this.topPredictions = const [],
    this.inferenceTimeMs,
  });

  final String label;
  final double confidence;
  final List<ClassScore> topPredictions;
  final int? inferenceTimeMs;

  /// Formats PlantVillage labels like `Tomato___Early_blight` into
  /// `Tomato - Early Blight`.
  String get displayLabel => formatPlantLabel(label);

  static String formatPlantLabel(String raw) {
    final parts = raw.split('___');
    if (parts.length == 2) {
      final plant = _cleanToken(parts[0]);
      final condition = _cleanToken(parts[1]);
      return '$plant — $condition';
    }
    return _cleanToken(raw);
  }

  static String _cleanToken(String token) {
    return token
        .replaceAll('_', ' ')
        .replaceAll(',', ', ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
  }
}

/// Confidence score for an individual class label.
class ClassScore {
  const ClassScore({required this.label, required this.confidence});

  final String label;
  final double confidence;

  String get displayLabel => PredictionResult.formatPlantLabel(label);
}

/// Contract for plant disease classification services (enables testing & mock injection).
abstract class PlantDiseaseClassifier {
  Future<void> initialize();
  Future<PredictionResult> classifyImage(Uint8List imageBytes);
  Future<void> dispose();
}
