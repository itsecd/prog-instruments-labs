import 'package:flutter/material.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

import 'config/app_config.dart';
import 'screens/player_home_page.dart';
import 'theme/app_theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Supabase.initialize(
    url: AppConfig.supabaseUrl,
    anonKey: AppConfig.supabaseAnonKey,
  );
  runApp(const SongxterApp());
}

class SongxterApp extends StatelessWidget {
  const SongxterApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Songxter',
      debugShowCheckedModeBanner: false,
      theme: AppTheme.darkTheme,
      home: const PlayerHomePage(),
    );
  }
}
