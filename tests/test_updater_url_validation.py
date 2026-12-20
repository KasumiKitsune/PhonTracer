import json
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

from modules.updater import (
    DEFAULT_UPDATE_URL,
    MAX_RESPONSE_BYTES,
    fetch_latest_release,
    validate_feed_url,
    validate_release_url,
)
from modules.gui.dialogs.update_dialog import UpdateDialog


class _FakeHTTPResponse:
    def __init__(self, payload_bytes):
        self._payload = payload_bytes

    def read(self, amt=None):
        if amt is None:
            return self._payload
        return self._payload[:amt]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v2.0.0",
        "https://github.com/KasumiKitsune/PhonTracer/releases/download/v2.0.0/PhonTracer_Setup.exe",
        "HTTPS://GITHUB.COM/KasumiKitsune/PhonTracer/releases/tag/v2.0.0",
        "https://github.com:443/KasumiKitsune/PhonTracer/releases/latest",
    ],
)
def test_validate_release_url_accepts_trusted_https_urls(url):
    assert validate_release_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        # Non-HTTPS schemes
        "http://github.com/KasumiKitsune/PhonTracer/releases/latest",
        "file:///C:/Windows/System32/calc.exe",
        "javascript:alert(1)",
        "ms-msdt:/id%20PCWDiagnostic",
        "ftp://github.com/KasumiKitsune/PhonTracer/releases/latest",
        # Untrusted hosts
        "https://evil.example/KasumiKitsune/PhonTracer/releases/latest",
        "https://github.com.evil.example/KasumiKitsune/PhonTracer/releases/latest",
        "https://evilgithub.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://api.github.com/KasumiKitsune/PhonTracer/releases/latest",
        # Wrong repository path or traversal
        "https://github.com/OtherUser/PhonTracer/releases/latest",
        "https://github.com/KasumiKitsune/OtherRepo/releases/latest",
        "https://github.com/KasumiKitsune/PhonTracer",
        "https://github.com/KasumiKitsune/PhonTracer/../../OtherUser/EvilRepo",
        "https://github.com/KasumiKitsune/PhonTracer\\..\\EvilRepo",
        # Embedded credentials
        "https://user:pass@github.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://user@github.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://@github.com/KasumiKitsune/PhonTracer/releases/latest",
        # Whitespace and control characters
        " https://github.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://github.com/KasumiKitsune/PhonTracer/releases/latest ",
        "https://github.com/KasumiKitsune/PhonTracer/releases/latest\r\n",
        "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v1\x00",
        "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v1 2",
        # Non-standard or malformed ports
        "https://github.com:8443/KasumiKitsune/PhonTracer/releases/latest",
        "https://github.com:notaport/KasumiKitsune/PhonTracer/releases/latest",
        # Empty / non-string values
        "",
        None,
        123,
        ["https://github.com/KasumiKitsune/PhonTracer/releases/latest"],
        {"url": "https://github.com/KasumiKitsune/PhonTracer/releases/latest"},
    ],
)
def test_validate_release_url_rejects_untrusted_or_malformed_urls(url):
    assert validate_release_url(url) is False


@pytest.mark.parametrize(
    "url,expected",
    [
        (DEFAULT_UPDATE_URL, True),
        ("HTTPS://API.GITHUB.COM/repos/KasumiKitsune/PhonTracer/releases/latest", True),
        ("http://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest", False),
        ("https://github.com/KasumiKitsune/PhonTracer/releases/latest", False),
        ("https://evil.example/repos/KasumiKitsune/PhonTracer/releases/latest", False),
        ("file:///etc/passwd", False),
        ("https://user:pass@api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest", False),
        ("https://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest\n", False),
        (None, False),
        (42, False),
    ],
)
def test_validate_feed_url(url, expected):
    assert validate_feed_url(url) is expected


def test_fetch_latest_release_rejects_invalid_feed_url_without_network():
    with patch.object(urllib.request, "urlopen") as mock_urlopen:
        assert fetch_latest_release(url="http://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest") is None
        assert fetch_latest_release(url="file:///etc/passwd") is None
        assert fetch_latest_release(url="https://evil.example/feed.json") is None
        assert fetch_latest_release(url=None) is None
        mock_urlopen.assert_not_called()


def _fake_opener(response):
    class _Opener:
        def open(self, req, timeout=None):
            return response
    return _Opener()


def test_fetch_latest_release_accepts_valid_release_payload():
    payload = json.dumps(
        {
            "tag_name": "v9.9.9",
            "html_url": "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v9.9.9",
            "body": "Bug fixes",
            "published_at": "2026-01-15T12:00:00Z",
        }
    ).encode("utf-8")

    with patch.object(urllib.request, "build_opener", return_value=_fake_opener(_FakeHTTPResponse(payload))):
        info = fetch_latest_release()

    assert info == {
        "latest_version": "v9.9.9",
        "download_url": "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v9.9.9",
        "changelog": "Bug fixes",
        "publish_date": "2026-01-15",
    }


def test_redirect_handler_blocks_downgrade_and_untrusted_host():
    from modules.updater import _StrictHttpsRedirectHandler

    handler = _StrictHttpsRedirectHandler()
    req = urllib.request.Request("https://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest")

    # Rejects http:// downgrade
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest")

    # Rejects untrusted host
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/payload.json")

    # Allows trusted HTTPS api.github.com redirect
    redirected = handler.redirect_request(
        req, None, 302, "Found", {}, "https://api.github.com/repositories/123/releases/latest"
    )
    assert redirected is not None
    assert redirected.full_url == "https://api.github.com/repositories/123/releases/latest"


@pytest.mark.parametrize(
    "payload_obj",
    [
        {
            "tag_name": "v9.9.9",
            "html_url": "http://github.com/KasumiKitsune/PhonTracer/releases/tag/v9.9.9",
        },
        {
            "tag_name": "v9.9.9",
            "html_url": "file:///C:/Windows/System32/cmd.exe",
        },
        {
            "tag_name": "v9.9.9",
            "html_url": "ms-msdt:/id%20PCWDiagnostic",
        },
        {
            "tag_name": "v9.9.9",
            "html_url": "https://evil.example/KasumiKitsune/PhonTracer/releases/tag/v9.9.9",
        },
        {
            "tag_name": "v9.9.9",
            "html_url": "https://user:pass@github.com/KasumiKitsune/PhonTracer/releases/tag/v9.9.9",
        },
        {
            "tag_name": "v9.9.9",
            "html_url": None,
            "download_url": None,
        },
        {
            "tag_name": "v9.9.9",
            "html_url": 12345,
        },
        {
            "tag_name": "v9.9.9",
            "download_url": ["https://github.com/KasumiKitsune/PhonTracer/releases/tag/v9.9.9"],
        },
        ["not", "a", "dict"],
    ],
)
def test_fetch_latest_release_rejects_untrusted_or_non_string_download_urls(payload_obj):
    payload = json.dumps(payload_obj).encode("utf-8")
    with patch.object(urllib.request, "build_opener", return_value=_fake_opener(_FakeHTTPResponse(payload))):
        assert fetch_latest_release() is None


def test_fetch_latest_release_rejects_oversized_response():
    oversized_payload = b"{" + (b" " * MAX_RESPONSE_BYTES) + b"}"
    with patch.object(urllib.request, "build_opener", return_value=_fake_opener(_FakeHTTPResponse(oversized_payload))):
        assert fetch_latest_release() is None


def test_update_dialog_open_download_url_allows_valid_release_url():
    dialog = UpdateDialog.__new__(UpdateDialog)
    dialog.download_url = "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v2.0.0"
    dialog.destroy = MagicMock()

    with patch("modules.gui.dialogs.update_dialog.webbrowser.open") as mock_open:
        dialog.open_download_url()

    mock_open.assert_called_once_with("https://github.com/KasumiKitsune/PhonTracer/releases/tag/v2.0.0")
    dialog.destroy.assert_called_once()


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        None,
        123,
        "http://github.com/KasumiKitsune/PhonTracer/releases/latest",
        "file:///C:/Windows/System32/calc.exe",
        "ms-msdt:/id%20PCWDiagnostic",
        "https://evil.example/KasumiKitsune/PhonTracer/releases/latest",
        "https://user:pass@github.com/KasumiKitsune/PhonTracer/releases/latest",
        "https://github.com/KasumiKitsune/PhonTracer/releases/latest\r\n",
    ],
)
def test_update_dialog_open_download_url_blocks_invalid_urls(bad_url):
    dialog = UpdateDialog.__new__(UpdateDialog)
    dialog.download_url = bad_url
    dialog.destroy = MagicMock()

    with (
        patch("modules.gui.dialogs.update_dialog.webbrowser.open") as mock_open,
        patch("modules.gui.dialogs.update_dialog.messagebox.showwarning") as mock_warn,
    ):
        dialog.open_download_url()

    mock_open.assert_not_called()
    mock_warn.assert_called_once()
    dialog.destroy.assert_called_once()


def test_update_dialog_init_validates_and_sanitizes_download_url():
    def _build_dialog(info):
        with (
            patch("modules.gui.dialogs.update_dialog.ctk.CTkToplevel.__init__", return_value=None),
            patch.object(UpdateDialog, "title"),
            patch.object(UpdateDialog, "resizable"),
            patch.object(UpdateDialog, "winfo_screenwidth", return_value=1920),
            patch.object(UpdateDialog, "winfo_screenheight", return_value=1080),
            patch.object(UpdateDialog, "geometry"),
            patch.object(UpdateDialog, "configure"),
            patch.object(UpdateDialog, "transient"),
            patch.object(UpdateDialog, "grab_set"),
            patch.object(UpdateDialog, "focus_set"),
            patch("modules.gui.dialogs.update_dialog.ctk.CTkFrame"),
            patch.object(UpdateDialog, "setup_ui"),
        ):
            return UpdateDialog(MagicMock(), info)

    valid_url = "https://github.com/KasumiKitsune/PhonTracer/releases/tag/v2.0.0"
    valid_dialog = _build_dialog({"latest_version": "v2.0.0", "download_url": valid_url})
    assert valid_dialog.download_url == valid_url
    assert valid_dialog._has_valid_download_url is True

    invalid_dialog = _build_dialog({"latest_version": "v2.0.0", "download_url": "file:///C:/Windows/calc.exe"})
    assert invalid_dialog.download_url == ""
    assert invalid_dialog._has_valid_download_url is False

    non_string_dialog = _build_dialog({"latest_version": "v2.0.0", "download_url": 12345})
    assert non_string_dialog.download_url == ""
    assert non_string_dialog._has_valid_download_url is False