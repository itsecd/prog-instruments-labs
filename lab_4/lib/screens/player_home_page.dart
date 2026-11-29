import 'package:flutter/material.dart';

import '../controllers/audio_controller.dart';
import '../theme/app_theme.dart';
import '../widgets/bottom_player_bar.dart';
import '../widgets/song_cover.dart';

/// Главный экран со списком треков, поиском и мини-плеером.
class PlayerHomePage extends StatefulWidget {
  const PlayerHomePage({super.key});

  @override
  State<PlayerHomePage> createState() => _PlayerHomePageState();
}

class _PlayerHomePageState extends State<PlayerHomePage> {
  final AudioController _controller = AudioController();
  final TextEditingController _searchController = TextEditingController();

  @override
  void initState() {
    super.initState();
    _controller.addListener(_onControllerUpdated);
    _controller.loadSongs();
  }

  void _onControllerUpdated() {
    final error = _controller.errorMessage;
    if (error != null && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(error)),
      );
    }
    if (mounted) setState(() {});
  }

  @override
  void dispose() {
    _controller.removeListener(_onControllerUpdated);
    _controller.dispose();
    _searchController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final songs = _controller.filteredSongs;
    final currentSong = _controller.currentSong;

    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'Songxter',
          style: TextStyle(fontWeight: FontWeight.bold),
        ),
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _controller.loadSongs,
          ),
        ],
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
            child: TextField(
              controller: _searchController,
              onChanged: _controller.filterSongs,
              decoration: InputDecoration(
                hintText: 'Поиск по треку, артисту или альбому...',
                prefixIcon: const Icon(Icons.search),
                filled: true,
                fillColor: AppTheme.surface,
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide.none,
                ),
              ),
            ),
          ),
          Expanded(
            child: _controller.isLoading
                ? const Center(child: CircularProgressIndicator())
                : songs.isEmpty
                    ? const Center(child: Text('Треков пока нет'))
                    : RefreshIndicator(
                        onRefresh: _controller.loadSongs,
                        child: ListView.builder(
                          itemCount: songs.length,
                          itemBuilder: (context, index) {
                            final song = songs[index];
                            final isCurrent = index == _controller.currentIndex;

                            return ListTile(
                              leading: SongCover(coverUrl: song.coverUrl),
                              title: Text(
                                song.title,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(
                                  fontWeight: FontWeight.w600,
                                  color: isCurrent
                                      ? AppTheme.accent
                                      : Colors.white,
                                ),
                              ),
                              subtitle: Text(
                                '${song.artist} • ${song.album}',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(color: Colors.grey[400]),
                              ),
                              onTap: () => _controller.playSongAt(index),
                            );
                          },
                        ),
                      ),
          ),
          if (currentSong != null)
            BottomPlayerBar(song: currentSong, controller: _controller),
        ],
      ),
    );
  }
}
