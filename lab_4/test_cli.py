"""Проверки параметров запуска, переносимости данных и сообщений об ошибках."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from analysis import ABSOLUTE_PATH, AMPLITUDE, RELATIVE_PATH, build_dataframe
from main import cli, get_args


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = self.root / "annotation.csv"
        self.output = self.root / "result"

    def write_annotation(self, relative, absolute=""):
        pd.DataFrame({RELATIVE_PATH: [relative], ABSOLUTE_PATH: [absolute]}).to_csv(
            self.csv, index=False
        )

    def test_default_paths(self):
        args = get_args([])
        self.assertEqual(args.annotation_csv, Path("downloads/annotation.csv"))
        self.assertEqual(args.dataframe_dir, Path("analysis/dataframe"))
        self.assertEqual(args.graphics_dir, Path("analysis/graphics"))

    def test_explicit_directories_override_output(self):
        args = get_args(["-o", "result", "-d", "tables"])
        self.assertEqual(args.dataframe_dir, Path("tables"))
        self.assertEqual(args.graphics_dir, Path("result/graphics"))
        args = get_args(["--output_dir", "result", "--graphics_dir", "plots"])
        self.assertEqual(args.dataframe_dir, Path("result/dataframe"))
        self.assertEqual(args.graphics_dir, Path("plots"))

    @patch("matplotlib.pyplot.show")
    def test_moved_dataset_and_silence(self, show):
        (self.root / "country").mkdir()
        sf.write(self.root / "country/820.wav", np.zeros(32), 8000)
        self.write_annotation("country/820.wav", r"C:\old\country\820.wav")
        with redirect_stdout(StringIO()):
            code = cli(["-a", str(self.csv), "-o", str(self.output), "--no-show"])
        self.assertEqual(code, 0)
        show.assert_not_called()
        result = pd.read_csv(self.output / "dataframe/analysis_dataframe.csv")
        self.assertEqual(result.at[0, AMPLITUDE], 0.0)
        self.assertTrue((self.output / "graphics/amplitude_histogram.png").is_file())

    def test_missing_audio_stops_analysis(self):
        self.write_annotation("missing.wav")
        errors = StringIO()
        with redirect_stderr(errors):
            code = cli(["-a", str(self.csv), "-o", str(self.output)])
        self.assertEqual(code, 1)
        self.assertIn("missing.wav", errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_bad_audio(self):
        self.write_annotation("bad.wav")
        (self.root / "bad.wav").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "bad.wav"):
            build_dataframe(self.csv)

    def test_empty_annotation(self):
        pd.DataFrame(columns=[RELATIVE_PATH, ABSOLUTE_PATH]).to_csv(
            self.csv, index=False
        )
        with self.assertRaisesRegex(ValueError, "нет аудиозаписей"):
            build_dataframe(self.csv)

    def test_missing_column(self):
        pd.DataFrame({RELATIVE_PATH: ["a.wav"]}).to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, ABSOLUTE_PATH):
            build_dataframe(self.csv)


if __name__ == "__main__":
    unittest.main()
