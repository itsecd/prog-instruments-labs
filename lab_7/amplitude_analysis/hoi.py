"""Модуль для обработки аудиофайлов и извлечения метаданных (оптимизированная версия)."""
import os
from typing import Tuple
import numpy as np
import soundfile as sf

# librosa больше не импортируется на уровне модуля: только как fallback,
# если soundfile не смог прочитать формат. Это убирает разовый импорт
# librosa/scipy/numba (~52 с) из горячего пути.
_librosa = None

def _get_librosa():
    global _librosa
    if _librosa is None:
        import librosa
        _librosa = librosa
    return _librosa

def _load_audio(file_path: str) -> Tuple[np.ndarray, int]:
    """Быстрая загрузка: soundfile напрямую, librosa только как fallback."""
    try:
        data, sr = sf.read(file_path, dtype="float32", always_2d=False)
    except Exception:
        data, sr = _get_librosa().load(file_path, sr=None, mono=True)
        return np.asarray(data, dtype=np.float32), sr
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr

class AudioProcessor:
    """Класс для обработки аудиофайлов и извлечения метаданных."""

    @staticmethod
    def get_min_amplitude_practical(file_path: str, threshold: float = 0.001) -> float:
        try:
            audio_data, _ = _load_audio(file_path)
            abs_amplitudes = np.abs(audio_data)
            above = abs_amplitudes[abs_amplitudes > threshold]
            practical_min = np.min(above) if len(above) > 0 else np.max(abs_amplitudes)
            return round(practical_min, 6)
        except Exception as e:
            raise Exception(f"Ошибка при получении практической амплитуды файла {file_path}: {e}")

    @staticmethod
    def get_min_amplitude(file_path: str) -> float:
        try:
            audio_data, _ = _load_audio(file_path)
            return round(np.min(np.abs(audio_data)), 8)
        except Exception as e:
            raise Exception(f"Ошибка при получении амплитуды файла {file_path}: {e}")

    @staticmethod
    def get_amplitude_percentile(file_path: str, percentile: float = 1.0) -> float:
        try:
            audio_data, _ = _load_audio(file_path)
            return round(np.percentile(np.abs(audio_data), percentile), 8)
        except Exception as e:
            raise Exception(f"Ошибка при получении процентиля амплитуды: {e}")

    @staticmethod
    def get_amplitude_statistics(file_path: str) -> dict:
        try:
            audio_data, sample_rate = _load_audio(file_path)
            abs_amplitudes = np.abs(audio_data)
            # повторные тяжёлые операции считаем один раз
            squared = audio_data * audio_data
            rms = np.sqrt(np.mean(squared))
            max_abs = np.max(abs_amplitudes)
            min_abs = np.min(abs_amplitudes)
            # ОДИН проход вместо 9 отдельных np.percentile + отдельной медианы
            p = np.percentile(abs_amplitudes, [1, 5, 10, 25, 50, 75, 90, 95, 99])
            stats = {
                'duration': round(len(audio_data) / sample_rate, 3),
                'sample_rate': sample_rate,
                'total_samples': len(audio_data),
                'min_amplitude_abs': round(min_abs, 8),
                'max_amplitude_abs': round(max_abs, 6),
                'mean_amplitude_abs': round(np.mean(abs_amplitudes), 6),
                'median_amplitude_abs': round(p[4], 6),
                'std_amplitude_abs': round(np.std(abs_amplitudes), 8),
                'rms_amplitude': round(rms, 6),
                'p01_amplitude': round(p[0], 8),
                'p05_amplitude': round(p[1], 8),
                'p10_amplitude': round(p[2], 8),
                'p25_amplitude': round(p[3], 8),
                'p50_amplitude': round(p[4], 8),
                'p75_amplitude': round(p[5], 8),
                'p90_amplitude': round(p[6], 8),
                'p95_amplitude': round(p[7], 8),
                'p99_amplitude': round(p[8], 8),
                'dynamic_range_db': round(20 * np.log10(max_abs / max(min_abs, 1e-10)), 2),
                'crest_factor': round(max_abs / max(rms, 1e-10), 2),
            }
            return stats
        except Exception as e:
            raise Exception(f"Ошибка при получении статистики сигнала {file_path}: {e}")