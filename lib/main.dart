import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:image_picker/image_picker.dart';

import 'models/prediction_result.dart';
import 'services/leaf_classifier.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const LeafLensApp());
}

class LeafLensApp extends StatelessWidget {
  const LeafLensApp({super.key, this.classifier});

  final PlantDiseaseClassifier? classifier;

  @override
  Widget build(BuildContext context) {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFF2E7D32),
      brightness: Brightness.light,
    );

    return MaterialApp(
      title: 'LeafLens',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: colorScheme,
        scaffoldBackgroundColor: const Color(0xFFF6FAF6),
        cardTheme: CardThemeData(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: BorderSide(color: colorScheme.outlineVariant),
          ),
        ),
      ),
      home: LeafLensHomePage(classifier: classifier),
    );
  }
}

class LeafLensHomePage extends StatefulWidget {
  const LeafLensHomePage({super.key, this.classifier});

  final PlantDiseaseClassifier? classifier;

  @override
  State<LeafLensHomePage> createState() => _LeafLensHomePageState();
}

class _LeafLensHomePageState extends State<LeafLensHomePage> {
  final ImagePicker _picker = ImagePicker();
  late final PlantDiseaseClassifier _classifier;
  late final bool _ownsClassifier;

  Uint8List? _selectedImageBytes;
  String? _selectedFileName;
  PredictionResult? _prediction;
  String? _statusMessage;
  bool _isClassifying = false;

  @override
  void initState() {
    super.initState();
    _ownsClassifier = widget.classifier == null;
    _classifier = widget.classifier ?? TFLiteLeafClassifier();
  }

  @override
  void dispose() {
    if (_ownsClassifier) {
      _classifier.dispose();
    }
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 92,
      );
      if (file == null) return;

      final bytes = await file.readAsBytes();
      if (!mounted) return;
      setState(() {
        _selectedImageBytes = bytes;
        _selectedFileName = file.name;
        _prediction = null;
        _statusMessage = null;
      });
    } on UnimplementedError {
      if (!mounted) return;
      setState(() {
        _statusMessage =
            'Camera capture is not natively supported on this desktop platform. Please use Gallery to select an image file.';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _statusMessage = 'Unable to pick image: $e';
      });
    }
  }

  Future<void> _classify() async {
    final bytes = _selectedImageBytes;
    if (bytes == null) return;

    setState(() {
      _isClassifying = true;
      _statusMessage = null;
    });

    try {
      await _classifier.initialize();
      final result = await _classifier.classifyImage(bytes);
      if (!mounted) return;
      setState(() {
        _prediction = result;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _statusMessage = 'Classification failed: $e';
      });
    } finally {
      if (mounted) {
        setState(() {
          _isClassifying = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Scaffold(
      appBar: AppBar(
        backgroundColor: colors.surface,
        title: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.eco_rounded, color: colors.primary),
            const SizedBox(width: 8),
            const Text(
              'LeafLens',
              style: TextStyle(fontWeight: FontWeight.w700),
            ),
          ],
        ),
        centerTitle: true,
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 640),
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(20),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text(
                    'On-Device Plant Disease Classifier',
                    style: theme.textTheme.titleMedium?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                    textAlign: TextAlign.center,
                  ),
                  const SizedBox(height: 16),
                  _ImagePreviewCard(
                    imageBytes: _selectedImageBytes,
                    fileName: _selectedFileName,
                  ),
                  const SizedBox(height: 16),
                  Row(
                    children: [
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: _isClassifying
                              ? null
                              : () => _pickImage(ImageSource.camera),
                          icon: const Icon(Icons.camera_alt_outlined),
                          label: const Text('Camera'),
                          style: OutlinedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 14),
                          ),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: _isClassifying
                              ? null
                              : () => _pickImage(ImageSource.gallery),
                          icon: const Icon(Icons.photo_library_outlined),
                          label: const Text('Gallery'),
                          style: OutlinedButton.styleFrom(
                            padding: const EdgeInsets.symmetric(vertical: 14),
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  FilledButton.icon(
                    onPressed: (_selectedImageBytes != null && !_isClassifying)
                        ? _classify
                        : null,
                    icon: _isClassifying
                        ? SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(
                              strokeWidth: 2,
                              color: colors.onPrimary,
                            ),
                          )
                        : const Icon(Icons.biotech_outlined),
                    label: Text(_isClassifying ? 'Classifying...' : 'Classify'),
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      textStyle: const TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  if (_statusMessage != null) ...[
                    const SizedBox(height: 16),
                    _StatusBanner(message: _statusMessage!),
                  ],
                  if (_prediction != null) ...[
                    const SizedBox(height: 20),
                    _PredictionCard(result: _prediction!),
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _ImagePreviewCard extends StatelessWidget {
  const _ImagePreviewCard({
    required this.imageBytes,
    required this.fileName,
  });

  final Uint8List? imageBytes;
  final String? fileName;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;

    return Card(
      clipBehavior: Clip.antiAlias,
      child: SizedBox(
        height: 280,
        child: imageBytes == null
            ? Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(
                    Icons.local_florist_outlined,
                    size: 56,
                    color: colors.primary.withValues(alpha: 0.7),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    'Select or capture a plant leaf photo',
                    style: Theme.of(context).textTheme.bodyLarge?.copyWith(
                          color: colors.onSurfaceVariant,
                        ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Images are resized to 224×224 on-device',
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                          color: colors.outline,
                        ),
                  ),
                ],
              )
            : Stack(
                fit: StackFit.expand,
                children: [
                  Image.memory(
                    imageBytes!,
                    fit: BoxFit.contain,
                  ),
                  if (fileName != null)
                    Positioned(
                      left: 10,
                      bottom: 10,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 4,
                        ),
                        decoration: BoxDecoration(
                          color: Colors.black54,
                          borderRadius: BorderRadius.circular(20),
                        ),
                        child: Text(
                          fileName!,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 12,
                          ),
                        ),
                      ),
                    ),
                ],
              ),
      ),
    );
  }
}

class _StatusBanner extends StatelessWidget {
  const _StatusBanner({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: colors.errorContainer,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(Icons.info_outline, color: colors.onErrorContainer),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: TextStyle(color: colors.onErrorContainer),
            ),
          ),
        ],
      ),
    );
  }
}

class _PredictionCard extends StatelessWidget {
  const _PredictionCard({required this.result});

  final PredictionResult result;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final confidencePct = (result.confidence * 100).clamp(0.0, 100.0);
    final isHealthy = result.label.toLowerCase().contains('healthy');

    return Card(
      color: colors.surface,
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(
                  isHealthy
                      ? Icons.verified_outlined
                      : Icons.coronavirus_outlined,
                  color: isHealthy ? Colors.green.shade700 : colors.primary,
                ),
                const SizedBox(width: 8),
                Text(
                  'Prediction Result',
                  style: theme.textTheme.labelLarge?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
                const Spacer(),
                if (result.inferenceTimeMs != null)
                  Text(
                    '${result.inferenceTimeMs} ms',
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: colors.outline,
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 10),
            Text(
              result.displayLabel,
              style: theme.textTheme.headlineSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Text(
                  'Confidence: ${confidencePct.toStringAsFixed(1)}%',
                  style: theme.textTheme.titleMedium?.copyWith(
                    color: colors.primary,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: LinearProgressIndicator(
                value: result.confidence.clamp(0.0, 1.0),
                minHeight: 8,
              ),
            ),
            if (result.topPredictions.length > 1) ...[
              const SizedBox(height: 16),
              const Divider(height: 1),
              const SizedBox(height: 12),
              Text(
                'Top Candidates',
                style: theme.textTheme.labelMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: 8),
              ...result.topPredictions.map(
                (item) => Padding(
                  padding: const EdgeInsets.symmetric(vertical: 3),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          item.displayLabel,
                          style: theme.textTheme.bodyMedium,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '${(item.confidence * 100).toStringAsFixed(1)}%',
                        style: theme.textTheme.bodyMedium?.copyWith(
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
