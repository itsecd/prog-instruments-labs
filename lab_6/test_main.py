import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from main import (
    main,
    plot_audio_comparison,
    print_audio_info,
    read_audio_file,
    save_audio_file,
    setup_logging,
    trim_audio,
)


def test_setup_logging(tmp_path: Path) -> None:
    """Test that setup_logging creates a DEBUG logger with console and file handlers."""
    log_file = tmp_path / "test_audio.log"
    logger = setup_logging(str(log_file))

    assert isinstance(logger, logging.Logger)
    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 2
    assert log_file.exists()

    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()


def test_trim_audio_exceeds_duration() -> None:
    """Test that trim_audio clamps end_time when it exceeds total audio length."""
    sample_rate = 100
    data = np.ones(300, dtype=np.float32) 

    trimmed = trim_audio(data, sample_rate, start_time=1.0, end_time=10.0)

    assert len(trimmed) == 200


def test_read_audio_file_not_found() -> None:
    """Test that read_audio_file exits with code 1 when the file does not exist."""
    with pytest.raises(SystemExit) as exc_info:
        read_audio_file("non_existent_audio_file.wav")

    assert exc_info.value.code == 1


def test_print_audio_info_mono_and_stereo() -> None:
    """Test duration calculation and channel reporting for mono and stereo signals."""
    sample_rate = 100
    mono_data = np.linspace(-0.5, 0.5, 250, dtype=np.float32)
    stereo_data = np.ones((400, 2), dtype=np.float32)

    assert print_audio_info(sample_rate, mono_data) == pytest.approx(2.5)
    assert print_audio_info(sample_rate, stereo_data) == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("start_time", "end_time", "expected_len"),
    [
        (0.0, 1.0, 100),
        (1.5, 4.0, 250),
        (3.0, 9.0, 600),
    ]
)
def test_trim_audio_valid_intervals(start_time: float, end_time: float, expected_len: int) -> None:
    """Test trim_audio across multiple valid time intervals using parametrization."""
    sample_rate = 100
    data = np.arange(900, dtype=np.float32)

    trimmed = trim_audio(data, sample_rate, start_time, end_time)

    assert len(trimmed) == expected_len
    assert np.array_equal(
        trimmed,
        data[int(start_time * sample_rate) : int(end_time * sample_rate)],
    )


@pytest.mark.parametrize(
    ("start_time", "end_time"),
    [
        (5.0, 5.0),
        (6.0, 2.0),
        (-3.0, -1.0),
    ],
)
def test_trim_audio_invalid_intervals(start_time: float, end_time: float) -> None:
    """Test that trim_audio exits when start_sample >= end_sample."""
    sample_rate = 100
    data = np.zeros(900, dtype=np.float32)

    with pytest.raises(SystemExit) as exc_info:
        trim_audio(data, sample_rate, start_time, end_time)

    assert exc_info.value.code == 1

@patch("soundfile.read")
def test_read_audio_file_mocked(mock_sf_read) -> None:
    """Test read_audio_file using a mock for soundfile.read."""
    fake_data = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    mock_sf_read.return_value = (fake_data, 44100)

    sample_rate, data = read_audio_file("dummy_9s.wav")

    mock_sf_read.assert_called_once_with("dummy_9s.wav")
    assert sample_rate == 44100
    assert np.array_equal(data, fake_data)


@patch("main.plt.show")
@patch("soundfile.write")
@patch("soundfile.read")
def test_save_plot_and_main_workflow(
    mock_sf_read,
    mock_sf_write,
    mock_plt_show,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test save_audio_file, waveform plotting, and full CLI main() flow with mocks."""
    in_file = tmp_path / "input_9s.wav"
    out_file = tmp_path / "output_trimmed.wav"
    in_file.write_bytes(b"RIFF")

    fake_stereo = np.ones((900, 2), dtype=np.float32)  # 9 seconds at 100 Hz
    mock_sf_read.return_value = (fake_stereo, 100)

    monkeypatch.setattr(
        "sys.argv", ["main.py", str(in_file), str(out_file), "1.0", "15.0"]
    )
    main()

    mock_sf_write.assert_called_once()
    mock_plt_show.assert_called_once()

    mono = np.ones(500, dtype=np.float32)
    plot_audio_comparison(mono, mono[:200], 5.0, 0.0, 2.0)
    assert mock_plt_show.call_count == 2

    # 3. Test save_audio_file error handling branch
    mock_sf_write.side_effect = RuntimeError("Disk write error")
    with pytest.raises(SystemExit) as exc_info:
        save_audio_file(str(out_file), 100, mono)
    assert exc_info.value.code == 1


@pytest.mark.parametrize(
    ("cli_args"),
    [
        ["main.py", "missing_file.wav", "out.wav", "0.0", "2.0"],
        ["main.py", "EXISTING", "out.wav", "-1.0", "2.0"],
        ["main.py", "EXISTING", "out.wav", "4.0", "2.0"],
    ],
)
def test_main_cli_validation_errors(
    cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test CLI argument validation error branches in main()."""
    existing_file = tmp_path / "valid.wav"
    existing_file.write_bytes(b"RIFF")

    resolved_args = [
        str(existing_file) if arg == "EXISTING" else arg for arg in cli_args
    ]
    monkeypatch.setattr("sys.argv", resolved_args)

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1