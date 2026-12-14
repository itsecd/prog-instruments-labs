import wave

import numpy as np
import pandas as pd
import pytest

from audio_processor import (
    assign_amp_range,
    calc_max_amp,
    create_max_amp,
    dataframe_read,
    filter_by_amp_range,
    sort_by_amp_range,
)


def _write_wav(path, samples: list[int]) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(np.array(samples, dtype=np.int16).tobytes())


def test_calc_max_amp(tmp_path):
    wav_file = tmp_path / "sample.wav"
    _write_wav(wav_file, [0, 16384, -32768])
    assert calc_max_amp(str(wav_file)) == pytest.approx(1.0)


def test_assign_amp_range():
    assert assign_amp_range(0.05) == "0-0.1"
    assert assign_amp_range(0.15) == "0.1-0.2"
    assert assign_amp_range(0.5) == "0.4-0.6"


def test_pipeline(tmp_path):
    wav1 = tmp_path / "a.wav"
    wav2 = tmp_path / "b.wav"
    _write_wav(wav1, [1000])
    _write_wav(wav2, [30000])

    csv_path = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "id": [1, 2],
            "absolute_path": [str(wav1), str(wav2)],
        }
    ).to_csv(csv_path, index=False)

    df = dataframe_read(str(csv_path))
    df = create_max_amp(df)
    df = sort_by_amp_range(df)

    assert list(df["amp_range"]) == ["0-0.1", "0.6-1.0"]
    filtered = filter_by_amp_range(df, "0-0.1")
    assert len(filtered) == 1
