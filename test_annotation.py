import os
import tempfile
import unittest
from pathlib import Path

from main import write_annotation
from profiling_demo import PNG, verify


class AnnotationTests(unittest.TestCase):
    def test_nested_and_root_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            nested = root / "red" / "nested"
            nested.mkdir(parents=True)
            blue = root / "blue"
            blue.mkdir()
            paths = [root / "root.png", nested / "a.PNG", blue / "b.png"]
            for path in paths:
                path.write_bytes(PNG)
            (blue / "ignore.txt").write_text("not an image")
            (blue / "folder.png").mkdir()
            destination = Path(temp) / "annotation.csv"
            relative_root = Path(os.path.relpath(root))
            expected = [relative_root / p.relative_to(root) for p in paths]
            self.assertEqual(write_annotation(relative_root, destination), len(paths))
            verify(relative_root, destination, sorted(expected))

    def test_file_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "images"
            color = root / "red"
            color.mkdir(parents=True)
            target = Path(temp) / "target.png"
            target.write_bytes(PNG)
            link = color / "linked.png"
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("Symbolic links unavailable")
            destination = Path(temp) / "annotation.csv"
            self.assertEqual(write_annotation(root, destination), 1)
            verify(root, destination, [link])


if __name__ == "__main__":
    unittest.main()
