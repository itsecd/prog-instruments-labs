"""Проверки, которые можно запускать до и после рефакторинга."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from analysis import assign_range, read_audio_mean_amplitude
from main import main


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write_audio(self, name, samples):
        path = self.root / name
        sf.write(path, np.array(samples, dtype=float), 8000, subtype="FLOAT")
        return str(path)

    def test_mono(self):
        path = self.write_audio("mono.wav", [-0.5, 0.25, 0])
        self.assertAlmostEqual(read_audio_mean_amplitude(path), 0.25)

    def test_stereo_channels_are_averaged_before_absolute_value(self):
        path = self.write_audio("stereo.wav", [[-0.5, 0.5], [0.25, 0.75]])
        self.assertAlmostEqual(read_audio_mean_amplitude(path), 0.25)

    def test_range_labels(self):
        self.assertEqual(assign_range(0.0), "0.000–0.010")
        self.assertEqual(assign_range(0.127), "0.120–0.130")
        self.assertEqual(assign_range(0.127, 0.05), "0.100–0.150")

    @patch("matplotlib.pyplot.show")
    def test_saved_results(self, show):
        names = ["loud.wav", "quiet.wav", "middle.wav"]
        paths = [
            self.write_audio(names[0], [0.375, -0.375]),
            self.write_audio(names[1], [0.125, -0.125]),
            self.write_audio(names[2], [0.128, -0.128]),
        ]
        csv_path = self.root / "annotation.csv"
        pd.DataFrame(
            {
                "Относительный путь": names,
                "Абсолютный путь": paths,
                "Жанр": ["A", "B", "C"],
            }
        ).to_csv(csv_path, index=False)
        tables = self.root / "tables"
        graphics = self.root / "plots"
        with redirect_stdout(StringIO()):
            main(str(csv_path), str(tables), str(graphics))
        show.assert_called_once()
        data = pd.read_csv(tables / "analysis_dataframe.csv")
        ordered = pd.read_csv(tables / "sorted_dataframe.csv")
        selected = pd.read_csv(tables / "filtered_dataframe.csv")
        self.assertEqual(
            list(data.columns),
            [
                "Относительный путь",
                "Абсолютный путь",
                "Средняя амплитуда",
                "Диапазон амплитуды",
            ],
        )
        self.assertEqual(data["Относительный путь"].tolist(), names)
        self.assertEqual(ordered["Относительный путь"].tolist(), names[1:] + names[:1])
        self.assertEqual(selected["Относительный путь"].tolist(), names[1:])
        self.assertEqual(selected["Диапазон амплитуды"].tolist(), ["0.120–0.130"] * 2)
        image = graphics / "amplitude_histogram.png"
        self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
