import 'package:flutter/material.dart';
import 'package:just_audio/just_audio.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

const String supabaseUrl = 'https://example.supabase.co';
const String supabaseKey = 'public-anon-key-placeholder';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Supabase.initialize(
    url: supabaseUrl,
    anonKey: supabaseKey,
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
      theme: ThemeData.dark().copyWith(
        scaffoldBackgroundColor: const Color(0xFF121212),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF1DB954),
          surface: Color(0xFF1E1E1E),
        ),
      ),
      home: const PlayerHomePage(),
    );
  }
}

class Song {
  final dynamic id;
  final String title;
  final String artist;
  final String album;
  final String fileUrl;
  final String? coverUrl;

  Song({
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
      title: map['title'] ?? 'Без названия',
      artist: map['artist'] ?? 'Неизвестный артист',
      album: map['album'] ?? 'Без альбома',
      fileUrl: map['file_url'] ?? '',
      coverUrl: map['cover_url'],
    );
  }
}

class PlayerHomePage extends StatefulWidget {
  const PlayerHomePage({super.key});

  @override
  State<PlayerHomePage> createState() => _PlayerHomePageState();
}

class _PlayerHomePageState extends State<PlayerHomePage> {
  final AudioPlayer _audioPlayer = AudioPlayer();
  final TextEditingController _searchController = TextEditingController();

  List<Song> _songs = [];
  List<Song> _filteredSongs = [];
  int _currentIndex = -1;
  bool _isLoading = true;

  @override
  void initState() {
    super.initState();
    _loadSongs();

    _audioPlayer.playerStateStream.listen((state) {
      if (state.processingState == ProcessingState.completed) {
        _playNext();
      }
    });
  }

  Future<void> _loadSongs() async {
    setState(() => _isLoading = true);
    try {
      final response = await Supabase.instance.client
          .from('songs')
          .select()
          .order('id', ascending: false);

      final loaded = (response as List)
          .map((item) => Song.fromMap(item as Map<String, dynamic>))
          .where((s) => s.fileUrl.isNotEmpty)
          .toList();

      setState(() {
        _songs = loaded;
        _filteredSongs = loaded;
        _isLoading = false;
      });
    } catch (e) {
      setState(() => _isLoading = false);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Ошибка загрузки треков: $e')),
        );
      }
    }
  }

  void _filterSongs(String query) {
    final q = query.toLowerCase().trim();
    setState(() {
      if (q.isEmpty) {
        _filteredSongs = _songs;
      } else {
        _filteredSongs = _songs.where((s) {
          return s.title.toLowerCase().contains(q) ||
              s.artist.toLowerCase().contains(q) ||
              s.album.toLowerCase().contains(q);
        }).toList();
      }
    });
  }

  Future<void> _playSongAt(int index) async {
    if (index < 0 || index >= _filteredSongs.length) return;
    setState(() => _currentIndex = index);
    try {
      await _audioPlayer.setUrl(_filteredSongs[index].fileUrl);
      await _audioPlayer.play();
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Не удалось воспроизвести трек: $e')),
        );
      }
    }
  }

  void _playNext() {
    if (_filteredSongs.isEmpty) return;
    final nextIndex = (_currentIndex + 1) % _filteredSongs.length;
    _playSongAt(nextIndex);
  }

  void _playPrevious() {
    if (_filteredSongs.isEmpty) return;
    final prevIndex =
        (_currentIndex - 1 + _filteredSongs.length) % _filteredSongs.length;
    _playSongAt(prevIndex);
  }

  String _formatDuration(Duration d) {
    final minutes = d.inMinutes.remainder(60).toString().padLeft(2, '0');
    final seconds = d.inSeconds.remainder(60).toString().padLeft(2, '0');
    return '$minutes:$seconds';
  }

  @override
  void dispose() {
    _audioPlayer.dispose();
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final currentSong =
        (_currentIndex >= 0 && _currentIndex < _filteredSongs.length)
            ? _filteredSongs[_currentIndex]
            : null;

    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'Songxter',
          style: TextStyle(fontWeight: FontWeight.bold),
        ),
        backgroundColor: const Color(0xFF121212),
        elevation: 0,
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _loadSongs,
          ),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: TextField(
              controller: _searchController,
              onChanged: _filterSongs,
              decoration: InputDecoration(
                hintText: 'Поиск по треку, артисту или альбому...',
                prefixIcon: const Icon(Icons.search),
                filled: true,
                fillColor: const Color(0xFF1E1E1E),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide.none,
                ),
              ),
            ),
          ),
          Expanded(
            child: _isLoading
                ? const Center(child: CircularProgressIndicator())
                : _filteredSongs.isEmpty
                    ? const Center(child: Text('Треков пока нет'))
                    : RefreshIndicator(
                        onRefresh: _loadSongs,
                        child: ListView.builder(
                          itemCount: _filteredSongs.length,
                          itemBuilder: (context, index) {
                            final song = _filteredSongs[index];
                            final isCurrent = index == _currentIndex;

                            return ListTile(
                              leading: ClipRRect(
                                borderRadius: BorderRadius.circular(8),
                                child: song.coverUrl != null
                                    ? Image.network(
                                        song.coverUrl!,
                                        width: 48,
                                        height: 48,
                                        fit: BoxFit.cover,
                                        errorBuilder: (_, __, ___) =>
                                            _defaultCover(),
                                      )
                                    : _defaultCover(),
                              ),
                              title: Text(
                                song.title,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(
                                  fontWeight: FontWeight.w600,
                                  color: isCurrent
                                      ? const Color(0xFF1DB954)
                                      : Colors.white,
                                ),
                              ),
                              subtitle: Text(
                                '${song.artist} • ${song.album}',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(color: Colors.grey[400]),
                              ),
                              onTap: () => _playSongAt(index),
                            );
                          },
                        ),
                      ),
          ),
          if (currentSong != null) _buildBottomPlayer(currentSong),
        ],
      ),
    );
  }

  Widget _defaultCover() {
    return Container(
      width: 48,
      height: 48,
      color: const Color(0xFF2A2A2A),
      child: const Icon(Icons.music_note, color: Colors.white54),
    );
  }

  Widget _buildBottomPlayer(Song song) {
    return Container(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 16),
      decoration: const BoxDecoration(
        color: Color(0xFF1E1E1E),
        border: Border(top: BorderSide(color: Colors.white10)),
      ),
      child: SafeArea(
        top: false,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                ClipRRect(
                  borderRadius: BorderRadius.circular(6),
                  child: song.coverUrl != null
                      ? Image.network(
                          song.coverUrl!,
                          width: 44,
                          height: 44,
                          fit: BoxFit.cover,
                          errorBuilder: (_, __, ___) => _defaultCover(),
                        )
                      : _defaultCover(),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        song.title,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontWeight: FontWeight.bold),
                      ),
                      Text(
                        song.artist,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(color: Colors.grey[400], fontSize: 12),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  icon: const Icon(Icons.skip_previous),
                  onPressed: _playPrevious,
                ),
                StreamBuilder<bool>(
                  stream: _audioPlayer.playingStream,
                  builder: (context, snapshot) {
                    final isPlaying = snapshot.data ?? false;
                    return IconButton(
                      iconSize: 36,
                      icon: Icon(
                        isPlaying
                            ? Icons.pause_circle_filled
                            : Icons.play_circle_filled,
                        color: const Color(0xFF1DB954),
                      ),
                      onPressed: () {
                        if (isPlaying) {
                          _audioPlayer.pause();
                        } else {
                          _audioPlayer.play();
                        }
                      },
                    );
                  },
                ),
                IconButton(
                  icon: const Icon(Icons.skip_next),
                  onPressed: _playNext,
                ),
              ],
            ),
            StreamBuilder<Duration>(
              stream: _audioPlayer.positionStream,
              builder: (context, posSnapshot) {
                final position = posSnapshot.data ?? Duration.zero;
                final duration = _audioPlayer.duration ?? Duration.zero;
                final maxVal = duration.inMilliseconds > 0
                    ? duration.inMilliseconds.toDouble()
                    : 1.0;
                final curVal = position.inMilliseconds
                    .clamp(0, duration.inMilliseconds)
                    .toDouble();

                return Row(
                  children: [
                    Text(
                      _formatDuration(position),
                      style: TextStyle(fontSize: 11, color: Colors.grey[400]),
                    ),
                    Expanded(
                      child: Slider(
                        value: curVal,
                        max: maxVal,
                        onChanged: (value) {
                          _audioPlayer.seek(
                            Duration(milliseconds: value.toInt()),
                          );
                        },
                      ),
                    ),
                    Text(
                      _formatDuration(duration),
                      style: TextStyle(fontSize: 11, color: Colors.grey[400]),
                    ),
                  ],
                );
              },
            ),
          ],
        ),
      ),
    );
  }
}
