import pytest

from aidial_rag.url_utils import is_dial_api_url


@pytest.mark.parametrize(
    "url, expected",
    [
        # A Dial URL, with and without a path.
        ("http://dial.example.com/v1/files/bucket/file.txt", True),
        ("http://dial.example.com/anything", True),
        # Path prefix semantics are preserved.
        ("http://dial.example.com/prefix/v1/files/x", True),
        # Look-alike hosts that only share a string prefix with the Dial URL.
        ("http://dial.example.com.attacker.com/v1/files/x", False),
        ("http://dial.example.com@attacker.com/v1/files/x", False),
        ("http://evil.dial.example.com/v1/files/x", False),
        ("http://attacker.com/v1/files/x", False),
        # Different port and scheme.
        ("http://dial.example.com:9999/v1/files/x", False),
        ("https://dial.example.com/v1/files/x", False),
    ],
)
def test_is_dial_api_url(url, expected):
    assert is_dial_api_url(url, "http://dial.example.com") is expected


def test_is_dial_api_url_preserves_path_prefix():
    dial_url = "http://dial.example.com/prefix"
    assert is_dial_api_url(
        "http://dial.example.com/prefix/v1/files/x", dial_url
    )
    assert not is_dial_api_url(
        "http://dial.example.com/other/v1/files/x", dial_url
    )
