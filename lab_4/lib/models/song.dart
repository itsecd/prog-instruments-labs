/// Модель музыкального трека.
class Song {
  final dynamic id;
  final String title;
  final String artist;
  final String album;
  final String fileUrl;
  final String? coverUrl;

  const Song({
    required this.id,
    required this.title,
    required this.artist,
    required this.album,
    required this.fileUrl,
    this.coverUrl,
  });

  factory Song.fromMap(Map<String, dynamic> map) {
    return Song(
      id: map['id'],
      title: (map['title'] as String?) ?? 'Без названия',
      artist: (map['artist'] as String?) ?? 'Неизвестный артист',
      album: (map['album'] as String?) ?? 'Без альбома',
      fileUrl: (map['file_url'] as String?) ?? '',
      coverUrl: map['cover_url'] as String?,
    );
  }

  /// Проверяет соответствие трека поисковому запросу.
  bool matchesQuery(String normalizedQuery) {
    if (normalizedQuery.isEmpty) return true;
    return title.toLowerCase().contains(normalizedQuery) ||
        artist.toLowerCase().contains(normalizedQuery) ||
        album.toLowerCase().contains(normalizedQuery);
  }
}
