import pytest
import pandas as pd
import numpy as np
from pathlib import Path 
import soundfile as sf
import matplotlib.pyplot as plt

from lab4 import (
  make_dataframe,
  name_columns,
  calculate_duration,
  create_column,
  sort_by_duration,
  filter_by_duration,
  make_and_save_graph,
  save_dataframe
)

@pytest.fixture
def valid_csv_file(tmp_path):
  """
  создает csv файл с тремя колонками
  """
  file = tmp_path / "valid_file.csv"

  df = pd.DataFrame({
    "filename": ["music1", "music2", "music3"],
    "absolute_path": ["/data/1.mp3", "/data/2.mp3", "/data/3.mp3"],
    "relative_path": ["1.mp3", "2.mp3", "3.mp3"]
  })

  df.to_csv(file, index = False)
  return file


@pytest.fixture
def valid_df():
  """
  возвращает DataFrame
  """
  return pd.DataFrame({
    "Absolute path": ["/data/1.mp3", "/data/2.mp3", "/data/3.mp3"],
    "Relative path": ["1.mp3", "2.mp3", "3.mp3"],
    "Audio duration": [1.047, 2.288, 6.69]
  })


def test_make_dataframe_count_col(tmp_path):
  """
  1 тест - проверяет, что срабатывает прописанное исключение
  при наличии в файле только одной колонки
  """
  file = tmp_path / "one_column.csv"
  df = pd.DataFrame({"filename": ["music1", "music2", "music3"]})
  df.to_csv(file, index = False)

  with pytest.raises(ValueError) as ve:
    make_dataframe(file)

  assert str(ve.value) == "В файле должно быть минимум две колонки"


def test_make_dataframe_2_3(valid_csv_file):
  """
  2 тест - проверяет, что при создании DataFrame
  берутся только вторая и третья колонки
  """
  result = make_dataframe(valid_csv_file)
  
  assert result.shape == (3, 2)
  assert result.iloc[0, 0] == "/data/1.mp3"
  assert result.iloc[0, 1] == "1.mp3"


@pytest.mark.parametrize(
  "names", [["absolute", "relative"], [1, 2], ["a", "b"], ["first", "second"]]
)
def test_name_columns(names):
  """
  3 тест - проверяет, что колонки, независимо от исходных имен,
  переименовываются корректно и данные в них не меняются
  """
  df = pd.DataFrame([["/data/1.mp3", "1.mp3"]], columns = names)
  result = name_columns(df)

  assert list(result.columns) == ["Absolute path", "Relative path"]
  assert result.iloc[0, 0] == "/data/1.mp3"
  assert result.iloc[0, 1] == "1.mp3"


@pytest.mark.parametrize("array_length, samplerate, expected", 
  [(16000, 16000, 1.0),
  (0, 16000, 0.0),
  (24000, 16000, 1.5),
  (16001, 16000, 1.0),
  (16005, 16000, 1.0),
  (44100, 44100, 1.0),
  (22050, 44100, 0.5),
  (1411200, 44100, 32.0),
  (5, 16000, 0.0)]
)
def test_calculate_duration(monkeypatch, array_length, samplerate, expected):
  """
  4 тест - проверяет правильность вычисления длительности аудиофайлов
  """
  row = pd.Series({"Absolute path": "music.mp3"})
  audio = np.zeros(array_length)
  
  monkeypatch.setattr(sf, "read", lambda path: (audio, samplerate))
  
  assert calculate_duration(row) == expected


def test_create_column(monkeypatch):
  """
  5 тест - проверяет, что колонка "Audio duration"
  добавляется и там есть значения
  """
  df = pd.DataFrame({"Absolute path": ["/data/1.mp3", "/data/2.mp3"], "Relative path": ["1.mp3", "2.mp3"]})
  monkeypatch.setattr(sf, "read", lambda path: (np.zeros(32000), 16000))
  result = create_column(df)

  assert "Audio duration" in result.columns
  assert list(result["Audio duration"]) == [2.0, 2.0]


def test_sort_by_duration_order():
  """
  6 тест - проверяет правильность сортировки по возрастанию
  """
  df = pd.DataFrame({"Audio duration": [10.5, 2.1, 100.0, 0.5, 210.5]})
  result = sort_by_duration(df)

  assert list(result["Audio duration"]) == [0.5, 2.1, 10.5, 100.0, 210.5]


def test_sort_by_duration_indexes():
  """
  7 тест - проверяет, что после сортировки индексы сбросились
  """
  df = pd.DataFrame({"Audio duration": [10.0, 5.0, 7.5]}, index = [1, 2, 3])
  result = sort_by_duration(df)

  assert list(result.index) == [0, 1, 2]


@pytest.mark.parametrize("durations, expected_len, expected_values",
  [([5, 15, 50, 120], 2, [15, 50]),
  ([10, 100], 0, []),
  ([9.999, 100.001], 0, []),
  ([10.001, 99.999], 2, [10.001, 99.999]),
  ([], 0, [])]
)
def test_filter_by_duration_borders(durations, expected_len, expected_values):
  """
  8 тест - проверка границ, по которым происходит фильтрация (10 и 100 секунд)
  """
  df = pd.DataFrame({"Audio duration": durations})
  result = filter_by_duration(df)

  assert len(result) == expected_len
  assert list(result["Audio duration"]) == expected_values


def test_make_and_save_graph(valid_df, monkeypatch, tmp_path):
  """
  9 тест - проверка того, что график строится и сохраняется в нужную директорию
  """
  png = tmp_path / "audio_duration_graph.png"
  monkeypatch.setattr(plt, "savefig", lambda filename, dpi: open(png, 'w').close())
  monkeypatch.setattr(plt, "show", lambda: None)
  make_and_save_graph(valid_df)
  
  assert png.exists()


def test_save_dataframe(valid_df, tmp_path):
  """
  10 тест - проверка того, что DataFrame успешно записывается в csv файл
  """
  result = tmp_path / "result.csv"
  save_dataframe(valid_df, result)
  
  assert result.exists()

  result_df = pd.read_csv(result)

  assert "Audio duration" in result_df.columns
  assert len(result_df) == 3