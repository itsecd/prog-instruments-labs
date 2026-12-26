from url_extractor import extract_mp3_urls


def test_streaming_parser_keeps_legacy_url_behavior() -> None:
    html = """
    <audio src="https://assets.mixkit.co/a.mp3"></audio>
    <a href="https://mixkit.co/b.mp3">b</a>
    <a href="/music/mixkit-c.mp3">c</a>
    <a href="https://elsewhere.test/no.mp3">ignored</a>
    <audio src="https://assets.mixkit.co/a.mp3"></audio>
    """

    assert extract_mp3_urls(html) == [
        "https://assets.mixkit.co/a.mp3",
        "https://mixkit.co/b.mp3",
        "https://mixkit.co/music/mixkit-c.mp3",
    ]
