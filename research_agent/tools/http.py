"""
Shared HTTPS helper for the tools.

Why this exists: Python installed from python.org on a Mac doesn't use the
Mac's own list of trusted certificates, so plain urllib calls fail with
"CERTIFICATE_VERIFY_FAILED". We use the `certifi` package's certificate list
instead, which works the same on every machine. Verification stays ON.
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
