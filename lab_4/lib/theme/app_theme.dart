import 'package:flutter/material.dart';

/// Палитра и тема приложения Songxter.
class AppTheme {
  const AppTheme._();

  static const Color background = Color(0xFF121212);
  static const Color surface = Color(0xFF1E1E1E);
  static const Color coverPlaceholder = Color(0xFF2A2A2A);
  static const Color accent = Color(0xFF1DB954);

  static ThemeData get darkTheme {
    return ThemeData.dark().copyWith(
      scaffoldBackgroundColor: background,
      colorScheme: const ColorScheme.dark(
        primary: accent,
        surface: surface,
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: background,
        elevation: 0,
      ),
    );
  }
}
