"""Конфигурация pytest: подменяем icrawler, чтобы тесты не ходили в сеть."""

import sys
import types


def _install_fake_icrawler():
    if "icrawler.builtin" in sys.modules:
        return

    icrawler = types.ModuleType("icrawler")
    builtin = types.ModuleType("icrawler.builtin")

    class BingImageCrawler:
        def __init__(self, *args, **kwargs):
            self.downloader = types.SimpleNamespace(timeout=15)

        def crawl(self, *args, **kwargs):
            return None

    builtin.BingImageCrawler = BingImageCrawler
    icrawler.builtin = builtin
    sys.modules["icrawler"] = icrawler
    sys.modules["icrawler.builtin"] = builtin


_install_fake_icrawler()