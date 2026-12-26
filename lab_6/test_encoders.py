"""Тесты кодирования содержимого электронных писем."""

from email.message import Message

import pytest

import encoders


@pytest.mark.parametrize("data, expected", [
    (b"", ""),
    (b"A", "QQ==\n"),
    (b"AB", "QUI=\n"),
    (b"ABC", "QUJD\n"),
])
def test_base64(data: bytes, expected: str) -> None:
    msg = Message()
    msg.set_payload(data)
    encoders.encode_base64(msg)
    assert msg["Content-Transfer-Encoding"] == "base64"
    assert msg.get_payload() == expected


def test_base64_wraps_at_76_characters() -> None:
    msg = Message()
    msg.set_payload(b"A" * 58)
    encoders.encode_base64(msg)
    assert msg.get_payload().splitlines() == ["QUFB" * 19, "QQ=="]


def test_quopri_escapes_special_bytes() -> None:
    msg = Message()
    msg.set_payload(b"A B=\t\xff")
    encoders.encode_quopri(msg)
    assert msg["Content-Transfer-Encoding"] == "quoted-printable"
    assert msg.get_payload() == "A=20B=3D=09=FF"


def test_quopri_escapes_remaining_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    def stub(data: bytes, quotetabs: bool) -> bytes:
        assert quotetabs is True
        return data

    monkeypatch.setattr(encoders, "_encodestring", stub)
    msg = Message()
    msg.set_payload(b"a b c")
    encoders.encode_quopri(msg)
    assert msg.get_payload() == "a=20b=20c"


@pytest.mark.parametrize("data, expected", [
    (b"\x7f", "7bit"),
    (b"\x80", "8bit"),
])
def test_7or8bit_ascii_boundary(data: bytes, expected: str) -> None:
    msg = Message()
    msg.set_payload(data)
    encoders.encode_7or8bit(msg)
    assert msg["Content-Transfer-Encoding"] == expected
    assert msg.get_payload(decode=True) == data


def test_7or8bit_multipart() -> None:
    msg = Message()
    msg.attach(Message())
    encoders.encode_7or8bit(msg)
    assert msg["Content-Transfer-Encoding"] == "7bit"


def test_noop_preserves_message() -> None:
    msg = Message()
    msg.set_payload(b"Hello!")
    before = msg.as_bytes()
    encoders.encode_noop(msg)
    assert msg.as_bytes() == before
