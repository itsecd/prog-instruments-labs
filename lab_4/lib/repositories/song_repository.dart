import 'package:supabase_flutter/supabase_flutter.dart';

import '../config/app_config.dart';
import '../models/song.dart';

/// Репозиторий для получения списка треков из Supabase.
class SongRepository {
  final SupabaseClient _client;

  SongRepository({SupabaseClient? client})
      : _client = client ?? Supabase.instance.client;

  Future<List<Song>> fetchAllSongs() async {
    final response = await _client
        .from(AppConfig.songsTable)
        .select()
        .order('id', ascending: false);

    return (response as List<dynamic>)
        .map((item) => Song.fromMap(item as Map<String, dynamic>))
        .where((song) => song.fileUrl.isNotEmpty)
        .toList();
  }
}
