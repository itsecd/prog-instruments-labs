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

