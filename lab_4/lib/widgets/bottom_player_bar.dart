import 'package:flutter/material.dart';

import '../controllers/audio_controller.dart';
import '../models/song.dart';
import '../theme/app_theme.dart';
import 'song_cover.dart';

/// Нижняя панель управления воспроизведением текущего трека.
class BottomPlayerBar extends StatelessWidget {
  final Song song;
  final AudioController controller;

  const BottomPlayerBar({
    super.key,
    required this.song,
    required this.controller,
  });

  String _formatDuration(Duration duration) {
    final minutes = duration.inMinutes.remainder(60).toString().padLeft(2, '0');
    final seconds = duration.inSeconds.remainder(60).toString().padLeft(2, '0');
    return '$minutes:$seconds';
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 16),
      decoration: const BoxDecoration(
        color: AppTheme.surface,
        border: Border(top: BorderSide(color: Colors.white10)),
      ),
      child: SafeArea(
        top: false,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                SongCover(coverUrl: song.coverUrl, size: 44, borderRadius: 6),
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
                  onPressed: controller.playPrevious,
                ),
                StreamBuilder<bool>(
                  stream: controller.playingStream,
                  builder: (context, snapshot) {
                    final isPlaying = snapshot.data ?? false;
                    return IconButton(
                      iconSize: 36,
                      icon: Icon(
                        isPlaying
                            ? Icons.pause_circle_filled
                            : Icons.play_circle_filled,
                        color: AppTheme.accent,
                      ),
                      onPressed: () => controller.togglePlayPause(isPlaying),
                    );
                  },
                ),
                IconButton(
                  icon: const Icon(Icons.skip_next),
                  onPressed: controller.playNext,
                ),
              ],
            ),
            StreamBuilder<Duration>(
              stream: controller.positionStream,
              builder: (context, posSnapshot) {
                final position = posSnapshot.data ?? Duration.zero;
                final duration = controller.duration;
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
                        onChanged: (value) => controller.seek(
                          Duration(milliseconds: value.toInt()),
                        ),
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
