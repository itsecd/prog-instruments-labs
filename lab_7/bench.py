import csv
import cProfile
import tracemalloc
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from requests import Response

from main import download_mp3, write_csv_annotation


def run(root):
    files = [root / f'{i}.mp3' for i in range(2000)]
    for path in files:
        path.touch()
    annotation = root / 'annotation.csv'
    profiler = cProfile.Profile()
    profiler.runcall(write_csv_annotation, files, annotation, root)
    profiler.print_stats(sort='cumulative')
    with annotation.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [(r['filename'], r['absolute_path'], r['relative_path']) for r in rows] == [
        (p.name, str(p.resolve()), p.name) for p in files]

    payload = b'x' * (16 * 1024**2)
    source = root / 'sample.mp3'
    source.write_bytes(payload)

    response = Response()
    response.status_code = 200
    with (
        source.open('rb') as stream,
        patch('main.fetch_html'),
        patch('main.extract_audio_urls', return_value=['sample.mp3']),
        patch('main.requests.get', return_value=response),
    ):
        response.raw = stream
        tracemalloc.start()
        try:
            downloaded = download_mp3('', '', root / 'out')
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert len(downloaded) == 1 and downloaded[0].read_bytes() == payload
    print(f'MP3): {peak / 1024**2:.2f} MiB')


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
