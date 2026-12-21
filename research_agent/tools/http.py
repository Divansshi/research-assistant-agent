"""
HTTPS helper shared by the tools.

python.org builds of Python on macOS don't use the system certificate store,
so plain urllib requests fail with CERTIFICATE_VERIFY_FAILED. This uses the
certifi bundle instead. Certificate verification stays on.
"""

from __future__ import annotations

import ssl
import urllib.request

try:
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # certifi missing: fall back to the system default
    SSL_CONTEXT = ssl.create_default_context()


def urlopen(request: urllib.request.Request, timeout: int):
    return urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT)
