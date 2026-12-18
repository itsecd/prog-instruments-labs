# Copyright Jonathan Hartley 2013. BSD 3-Clause license, see LICENSE file.
import sys
from unittest import TestCase, main, skipUnless
from unittest.mock import Mock, patch

from ..winterm import WinColor, WinStyle, WinTerm


class WinTermTest(TestCase):

    @patch('colorama.winterm.win32')
    def testInit(self, mockWin32):
        mockAttr = Mock()
        mockAttr.wAttributes = 7 + 6 * 16 + 8
        mockWin32.GetConsoleScreenBufferInfo.return_value = mockAttr
        term = WinTerm()
        self.assertEqual(term._fore, 7)
        self.assertEqual(term._back, 6)
        self.assertEqual(term._style, 8)

    @skipUnless(sys.platform.startswith("win"), "requires Windows")
    def testGetAttrs(self):
        term = WinTerm()

        term._fore = 0
        term._back = 0
        term._style = 0
        self.assertEqual(term.get_attrs(), 0)

        term._fore = WinColor.YELLOW
        self.assertEqual(term.get_attrs(), WinColor.YELLOW)

        term._back = WinColor.MAGENTA
        self.assertEqual(
            term.get_attrs(),
            WinColor.YELLOW + WinColor.MAGENTA * 16)

        term._style = WinStyle.BRIGHT
        self.assertEqual(
            term.get_attrs(),
            WinColor.YELLOW + WinColor.MAGENTA * 16 + WinStyle.BRIGHT)

    @patch('colorama.winterm.win32')
    def testResetAll(self, mockWin32):
        mockAttr = Mock()
        mockAttr.wAttributes = 1 + 2 * 16 + 8
        mockWin32.GetConsoleScreenBufferInfo.return_value = mockAttr
        term = WinTerm()

        term.set_console = Mock()
        term._fore = -1
        term._back = -1
        term._style = -1

        term.reset_all()

        self.assertEqual(term._fore, 1)
        self.assertEqual(term._back, 2)
        self.assertEqual(term._style, 8)
        self.assertEqual(term.set_console.called, True)

    @skipUnless(sys.platform.startswith("win"), "requires Windows")
    def testFore(self):
        term = WinTerm()
        term.set_console = Mock()
        term._fore = 0

        term.fore(5)

        self.assertEqual(term._fore, 5)
        self.assertEqual(term.set_console.called, True)

    @skipUnless(sys.platform.startswith("win"), "requires Windows")
    def testBack(self):
        term = WinTerm()
        term.set_console = Mock()
        term._back = 0

        term.back(5)

        self.assertEqual(term._back, 5)
        self.assertEqual(term.set_console.called, True)

    @skipUnless(sys.platform.startswith("win"), "requires Windows")
    def testStyle(self):
        term = WinTerm()
        term.set_console = Mock()
        term._style = 0

        term.style(22)

        self.assertEqual(term._style, 22)
        self.assertEqual(term.set_console.called, True)

    @patch('colorama.winterm.win32')
    def testSetConsole(self, mockWin32):
        mockAttr = Mock()
        mockAttr.wAttributes = 0
        mockWin32.GetConsoleScreenBufferInfo.return_value = mockAttr
        term = WinTerm()
        term.windll = Mock()

        term.set_console()

        self.assertEqual(
            mockWin32.SetConsoleTextAttribute.call_args,
            ((mockWin32.STDOUT, term.get_attrs()), {})
        )

    @patch('colorama.winterm.win32')
    def testSetConsoleOnStderr(self, mockWin32):
        mockAttr = Mock()
        mockAttr.wAttributes = 0
        mockWin32.GetConsoleScreenBufferInfo.return_value = mockAttr
        term = WinTerm()
        term.windll = Mock()

        term.set_console(on_stderr=True)

        self.assertEqual(
            mockWin32.SetConsoleTextAttribute.call_args,
            ((mockWin32.STDERR, term.get_attrs()), {})
        )


    @patch('colorama.winterm.win32')
    def test_cursor_operations_use_selected_stream(self, mock_win32):
        mock_win32.GetConsoleScreenBufferInfo.return_value.wAttributes = 0
        term = WinTerm()

        for on_stderr, handle in ((False, mock_win32.STDOUT),
                                  (True, mock_win32.STDERR)):
            with self.subTest(on_stderr=on_stderr):
                term.set_cursor_position((3, 5), on_stderr=on_stderr)
                mock_win32.SetConsoleCursorPosition.assert_called_with(handle, (3, 5))

                term.get_position = Mock()
                term.get_position.return_value.X = 3
                term.get_position.return_value.Y = 5
                term.cursor_adjust(2, -1, on_stderr=on_stderr)
                term.get_position.assert_called_with(handle)
                mock_win32.SetConsoleCursorPosition.assert_called_with(
                    handle, (4, 5), adjust=False)

    @patch('colorama.winterm.win32')
    def test_erase_operations_preserve_coordinates_and_attributes(self, mock_win32):
        info = mock_win32.GetConsoleScreenBufferInfo.return_value
        info.wAttributes = 7
        info.dwSize.X, info.dwSize.Y = 10, 4
        info.dwCursorPosition.X, info.dwCursorPosition.Y = 3, 2
        term = WinTerm()

        for on_stderr, handle in ((False, mock_win32.STDOUT),
                                  (True, mock_win32.STDERR)):
            for operation, mode, count, coord_args in (
                (term.erase_screen, 0, 17, None),
                (term.erase_screen, 1, 23, (0, 0)),
                (term.erase_screen, 2, 40, (0, 0)),
                (term.erase_line, 0, 7, None),
                (term.erase_line, 1, 3, (0, 2)),
                (term.erase_line, 2, 10, (0, 2)),
            ):
                with self.subTest(on_stderr=on_stderr, operation=operation.__name__, mode=mode):
                    mock_win32.reset_mock()
                    operation(mode, on_stderr=on_stderr)
                    mock_win32.GetConsoleScreenBufferInfo.assert_called_once_with(handle)
                    if coord_args is None:
                        coord = info.dwCursorPosition
                    else:
                        mock_win32.COORD.assert_called_once_with(*coord_args)
                        coord = mock_win32.COORD.return_value
                    mock_win32.FillConsoleOutputCharacter.assert_called_once_with(
                        handle, ' ', count, coord)
                    mock_win32.FillConsoleOutputAttribute.assert_called_once_with(
                        handle, term.get_attrs(), count, coord)
                    if operation == term.erase_screen and mode == 2:
                        mock_win32.SetConsoleCursorPosition.assert_called_once_with(
                            handle, (1, 1))
                    else:
                        mock_win32.SetConsoleCursorPosition.assert_not_called()


if __name__ == '__main__':
    main()
