import 'package:flutter_test/flutter_test.dart';

import '../lib/models/song.dart';

void main() {
  group('Song model', () {
    test('fromMap fills default fallbacks when optional fields are null', () {
      final song = Song.fromMap({
        'id': 1,
        'file_url': 'https://example.com/track.mp3',
      });

      expect(song.title, 'Без названия');
      expect(song.artist, 'Неизвестный артист');
      expect(song.album, 'Без альбома');
      expect(song.coverUrl, isNull);
    });

    test('matchesQuery checks title, artist and album case-insensitively', () {
      const song = Song(
        id: 2,
        title: 'Дофамин',
        artist: 'OG Buda',
        album: 'FREERIO 2',
        fileUrl: 'https://example.com/dopamine.mp3',
      );

      expect(song.matchesQuery('buda'), isTrue);
      expect(song.matchesQuery('freerio'), isTrue);
      expect(song.matchesQuery('дофамин'), isTrue);
      expect(song.matchesQuery('miyagi'), isFalse);
    });
  });
}
