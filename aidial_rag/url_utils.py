from urllib.parse import urlsplit


def is_dial_api_url(url: str, dial_url: str) -> bool:
    """
    Check that url belongs to the Dial API.

    Checks the host to reject look-alike hosts such as
    "https://dial.example.com.attacker.com", which the prefix check alone would
    accept. Checks the prefix to support a Dial API deployed under a path
    prefix.
    """
    return (
        url.startswith(dial_url)
        and urlsplit(url).netloc == urlsplit(dial_url).netloc
    )
