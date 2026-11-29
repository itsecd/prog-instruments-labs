import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:just_audio/just_audio.dart';

import '../models/song.dart';
import '../repositories/song_repository.dart';

/// Контроллер состояния плейлиста и аудиоплеера.
class AudioController extends ChangeNotifier {
  final SongRepository _repository;
  final AudioPlayer _player;
  StreamSubscription<PlayerState>? _playerStateSub;

  List<Song> _allSongs = [];
  List<Song> _filteredSongs = [];
  int _currentIndex = -1;
  bool _isLoading = false;
  String? _errorMessage;

  AudioController({
    SongRepository? repository,
    AudioPlayer? player,
  })  : _repository = repository ?? SongRepository(),
        _player = player ?? AudioPlayer() {
    _playerStateSub = _player.playerStateStream.listen((state) {
      if (state.processingState == ProcessingState.completed) {
        playNext();
      }
    });
  }

  List<Song> get filteredSongs => List.unmodifiable(_filteredSongs);
  int get currentIndex => _currentIndex;
  bool get isLoading => _isLoading;
  String? get errorMessage => _errorMessage;
  Stream<bool> get playingStream => _player.playingStream;
  Stream<Duration> get positionStream => _player.positionStream;
  Duration get duration => _player.duration ?? Duration.zero;

  Song? get currentSong =>
      (_currentIndex >= 0 && _currentIndex < _filteredSongs.length)
          ? _filteredSongs[_currentIndex]
          : null;

  Future<void> loadSongs() async {
    _isLoading = true;
    _errorMessage = null;
    notifyListeners();

    try {
      _allSongs = await _repository.fetchAllSongs();
      _filteredSongs = List.of(_allSongs);
    } catch (e) {
      _errorMessage = 'Ошибка загрузки треков: $e';
    } finally {
      _isLoading = false;
      notifyListeners();
    }
  }

  void filterSongs(String query) {
    final normalized = query.toLowerCase().trim();
    _filteredSongs = _allSongs
        .where((song) => song.matchesQuery(normalized))
        .toList();
    notifyListeners();
  }

  Future<void> playSongAt(int index) async {
    if (index < 0 || index >= _filteredSongs.length) return;
    _currentIndex = index;
    _errorMessage = null;
    notifyListeners();

    try {
      await _player.setUrl(_filteredSongs[index].fileUrl);
      await _player.play();
    } catch (e) {
      _errorMessage = 'Не удалось воспроизвести трек: $e';
      notifyListeners();
    }
  }

  Future<void> playNext() async {
    if (_filteredSongs.isEmpty) return;
    final nextIndex = (_currentIndex + 1) % _filteredSongs.length;
    await playSongAt(nextIndex);
  }

  Future<void> playPrevious() async {
    if (_filteredSongs.isEmpty) return;
    final prevIndex =
        (_currentIndex - 1 + _filteredSongs.length) % _filteredSongs.length;
    await playSongAt(prevIndex);
  }

  Future<void> togglePlayPause(bool isCurrentlyPlaying) async {
    if (isCurrentlyPlaying) {
      await _player.pause();
    } else {
      await _player.play();
    }
  }

  Future<void> seek(Duration position) => _player.seek(position);

  @override
  void dispose() {
    _playerStateSub?.cancel();
    _player.dispose();
    super.dispose();
  }
}
