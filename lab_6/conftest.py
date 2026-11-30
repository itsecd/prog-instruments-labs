import sys
import types


def _stub_qt():
    def _fake_class(name):
        return type(name, (), {"__init__": lambda self, *a, **kw: None})

    qt_widgets = types.ModuleType("PyQt5.QtWidgets")
    for cls in (
        "QApplication",
        "QMainWindow",
        "QWidget",
        "QVBoxLayout",
        "QLabel",
        "QLineEdit",
        "QTextEdit",
        "QPushButton",
    ):
        setattr(qt_widgets, cls, _fake_class(cls))

    pyqt5 = types.ModuleType("PyQt5")
    pyqt5.QtWidgets = qt_widgets

    sys.modules["PyQt5"] = pyqt5
    sys.modules["PyQt5.QtWidgets"] = qt_widgets


_stub_qt()