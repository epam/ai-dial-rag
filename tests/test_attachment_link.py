from unittest.mock import MagicMock

import pytest
from aidial_sdk.chat_completion import Choice
from pydantic import SecretStr

from aidial_rag.attachment_link import AttachmentLink
from aidial_rag.dial_config import DialConfig
from aidial_rag.errors import InvalidAttachmentError
from aidial_rag.request_context import RequestContext
from aidial_rag.resources.dial_limited_resources import DialLimitedResources
from tests.utils.user_limits_mock import user_limits_mock


@pytest.fixture
def request_context():
    return RequestContext(
        dial_config=DialConfig(
            dial_url="http://core.dial",
            api_key=SecretStr(""),
        ),
        choice=Choice(queue=MagicMock(), choice_index=0),
        dial_limited_resources=DialLimitedResources(user_limits_mock()),
    )


@pytest.mark.parametrize(
    "link, expected_absolute_url, expected_display_name",
    [
        (
            "http://example.com/absolute_link/file.txt",
            "http://example.com/absolute_link/file.txt",
            "http://example.com/absolute_link/file.txt",
        ),
        (
            "http://example.com/absolute%20link/file%231.txt",
            "http://example.com/absolute%20link/file%231.txt",
            "http://example.com/absolute%20link/file%231.txt",
        ),
        (
            "files/bucket/file.txt",
            "http://core.dial/v1/files/bucket/file.txt",
            "file.txt",
        ),
        (
            "files/bucket/folder%231/folder%232/file%233.txt",
            "http://core.dial/v1/files/bucket/folder%231/folder%232/file%233.txt",
            "folder#1/folder#2/file#3.txt",
        ),
        (
            "files/bucket/fo%24l%2B%3Dd%2Ce%23r%201/file.txt",
            "http://core.dial/v1/files/bucket/fo%24l%2B%3Dd%2Ce%23r%201/file.txt",
            "fo$l+=d,e#r 1/file.txt",
        ),
        (
            "files/bucket/my%20folder/my%20file%20(1).pdf",
            "http://core.dial/v1/files/bucket/my%20folder/my%20file%20(1).pdf",
            "my folder/my file (1).pdf",
        ),
        # Russian text
        (
            "files/bucket/%D0%BC%D0%BE%D1%8F%20%D0%BF%D0%B0%D0%BF%D0%BA%D0%B0/%D0%BC%D0%BE%D0%B9%20%D1%84%D0%B0%D0%B9%D0%BB%20%281%29.pdf",
            "http://core.dial/v1/files/bucket/%D0%BC%D0%BE%D1%8F%20%D0%BF%D0%B0%D0%BF%D0%BA%D0%B0/%D0%BC%D0%BE%D0%B9%20%D1%84%D0%B0%D0%B9%D0%BB%20%281%29.pdf",
            "моя папка/мой файл (1).pdf",
        ),
        # Turkish text
        (
            "files/bucket/klas%C3%B6r%C3%BCm/dosyam%20%281%29.pdf",
            "http://core.dial/v1/files/bucket/klas%C3%B6r%C3%BCm/dosyam%20%281%29.pdf",
            "klasörüm/dosyam (1).pdf",
        ),
        # Chinese text
        (
            "files/bucket/%E6%88%91%E7%9A%84%E6%96%87%E4%BB%B6%E5%A4%B9/%E6%88%91%E7%9A%84%E6%96%87%E4%BB%B6%20%281%29.pdf",
            "http://core.dial/v1/files/bucket/%E6%88%91%E7%9A%84%E6%96%87%E4%BB%B6%E5%A4%B9/%E6%88%91%E7%9A%84%E6%96%87%E4%BB%B6%20%281%29.pdf",
            "我的文件夹/我的文件 (1).pdf",
        ),
        # Japanese text
        (
            "files/bucket/%E7%A7%81%E3%81%AE%E3%83%95%E3%82%A9%E3%83%AB%E3%83%80/%E7%A7%81%E3%81%AE%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB%20%281%29.pdf",
            "http://core.dial/v1/files/bucket/%E7%A7%81%E3%81%AE%E3%83%95%E3%82%A9%E3%83%AB%E3%83%80/%E7%A7%81%E3%81%AE%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB%20%281%29.pdf",
            "私のフォルダ/私のファイル (1).pdf",
        ),
        # Korean text
        (
            "files/bucket/%EB%82%B4%20%ED%8F%B4%EB%8D%94/%EB%82%B4%20%ED%8C%8C%EC%9D%BC%281%29.pdf",
            "http://core.dial/v1/files/bucket/%EB%82%B4%20%ED%8F%B4%EB%8D%94/%EB%82%B4%20%ED%8C%8C%EC%9D%BC%281%29.pdf",
            "내 폴더/내 파일(1).pdf",
        ),
        # Swedish text with two ways to represent the same character in Unicode
        (
            "files/bucket/%C3%85str%C3%B6m/A%CC%8Astro%CC%88m.txt",
            "http://core.dial/v1/files/bucket/%C3%85str%C3%B6m/A%CC%8Astro%CC%88m.txt",
            "Åström/Åström.txt",
        ),
    ],
)
def test_attachment_link_from_link(
    request_context, link, expected_absolute_url, expected_display_name
):
    attachment_link = AttachmentLink.from_link(request_context, link)
    assert attachment_link.dial_link == link
    assert attachment_link.absolute_url == expected_absolute_url
    assert attachment_link.display_name == expected_display_name


@pytest.mark.parametrize(
    "link",
    [
        "/bucket/file.txt",
        "file.txt",
    ],
)
def test_attachment_link_errors(request_context, link):
    with pytest.raises(InvalidAttachmentError):
        AttachmentLink.from_link(request_context, link)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://core.dial/v1/files/bucket/file.txt", True),
        ("http://core.dial/anything", True),
        # Spoofed hosts that share a string prefix with the Dial URL.
        ("http://core.dial.attacker.com/v1/files/bucket/file.txt", False),
        ("http://core.dial@attacker.com/v1/files/bucket/file.txt", False),
        ("http://core.dial:9999/v1/files/bucket/file.txt", False),
        ("https://core.dial/v1/files/bucket/file.txt", False),
        ("http://evil.core.dial/v1/files/bucket/file.txt", False),
        ("http://attacker.com/v1/files/bucket/file.txt", False),
    ],
)
def test_is_dial_url(request_context, url, expected):
    assert request_context.is_dial_url(url) is expected


def test_spoofed_dial_url_has_no_metadata(request_context):
    # A URL on a look-alike host must not be treated as a Dial document,
    # otherwise the api-key would be sent to the attacker's host.
    attachment_link = AttachmentLink.from_link(
        request_context,
        "http://core.dial.attacker.com/v1/files/bucket/file.txt",
    )
    assert attachment_link.is_dial_document is False
    assert attachment_link.dial_metadata_url is None


@pytest.mark.parametrize(
    "link, expected_dial_link, expected_absolute_url, expected_metadata_url",
    [
        (
            "http://example.com/absolute_link/file.txt",
            "http://example.com/absolute_link/file.txt",
            "http://example.com/absolute_link/file.txt",
            None,
        ),
        (
            "files/bucket/file.txt",
            "files/bucket/file.txt",
            "http://core.dial/v1/files/bucket/file.txt",
            "http://core.dial/v1/metadata/files/bucket/file.txt",
        ),
        (
            "http://core.dial/v1/files/bucket/file.txt",
            "files/bucket/file.txt",
            "http://core.dial/v1/files/bucket/file.txt",
            "http://core.dial/v1/metadata/files/bucket/file.txt",
        ),
    ],
)
def test_metadata_url(
    request_context,
    link,
    expected_dial_link,
    expected_absolute_url,
    expected_metadata_url,
):
    attachment_link = AttachmentLink.from_link(request_context, link)
    assert attachment_link.dial_link == expected_dial_link
    assert attachment_link.absolute_url == expected_absolute_url
    assert attachment_link.dial_metadata_url == expected_metadata_url


@pytest.fixture
def prefixed_request_context():
    return RequestContext(
        dial_config=DialConfig(
            dial_url="http://core.dial/prefix/",
            api_key=SecretStr(""),
        ),
        choice=Choice(queue=MagicMock(), choice_index=0),
        dial_limited_resources=DialLimitedResources(user_limits_mock()),
    )


def test_dial_url_with_path_prefix(prefixed_request_context):
    request_context = prefixed_request_context

    attachment_link = AttachmentLink.from_link(
        request_context, "files/bucket/file.txt"
    )
    assert (
        attachment_link.absolute_url
        == "http://core.dial/prefix/v1/files/bucket/file.txt"
    )
    assert attachment_link.is_dial_document is True


def test_dial_url_with_path_prefix_rejects_other_paths(
    prefixed_request_context,
):
    # A URL on the same host but outside the Dial path prefix belongs to a
    # different application and must not be treated as a Dial document.
    assert prefixed_request_context.is_dial_url(
        "http://core.dial/prefix/v1/files/bucket/file.txt"
    )
    assert not prefixed_request_context.is_dial_url(
        "http://core.dial/other/v1/files/bucket/file.txt"
    )
