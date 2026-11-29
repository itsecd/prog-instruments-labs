import cProfile
import pstats
import io
import os
from image import create_annotation_csv


def profile_code():
    image_paths = [f"image_{i}.jpg" for i in range(1000)]
    directory = "fake_directory"

    create_annotation_csv(image_paths, "test_annotation.csv", directory)


if __name__ == "__main__":
    pr = cProfile.Profile()
    pr.enable()
    profile_code()
    pr.disable()

    s = io.StringIO()
    sortby = pstats.SortKey.TIME
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(10)
    print(s.getvalue())