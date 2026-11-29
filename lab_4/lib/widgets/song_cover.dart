import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// Переиспользуемый виджет обложки трека с заглушкой при ошибке загрузки.
class SongCover extends StatelessWidget {
  final String? coverUrl;
  final double size;
  final double borderRadius;

  const SongCover({
    super.key,
    required this.coverUrl,
    this.size = 48,
    this.borderRadius = 8,
  });

  @override
  Widget build(BuildContext context) {
    return ClipRRect(
      borderRadius: BorderRadius.circular(borderRadius),
      child: coverUrl != null && coverUrl!.isNotEmpty
          ? Image.network(
              coverUrl!,
              width: size,
              height: size,
              fit: BoxFit.cover,
              errorBuilder: (_, __, ___) => _placeholder(),
            )
          : _placeholder(),
    );
  }

  Widget _placeholder() {
    return Container(
      width: size,
      height: size,
      color: AppTheme.coverPlaceholder,
      child: const Icon(Icons.music_note, color: Colors.white54),
    );
  }
}
