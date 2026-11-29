"""Retry policy for synchronous, idempotent Hub reads."""

from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
import logging
import random
import sys
import time
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)
_MAX_ATTEMPTS = 6
_MAX_WAIT = 30


def _server_delay(headers):
    value = headers.get("Retry-After") if headers else None
    if value is None:
        return 0
    if value.isascii() and value.isdecimal():
        return int(value)
    try:
        until = parsedate_to_datetime(value)
        return max(0, (until - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0


def _retry_delay(error):
    # The SDK wraps failed HEAD requests in a cache miss on a cold cache.
    hub = sys.modules.get("huggingface_hub.errors")
    if hub and isinstance(error, hub.LocalEntryNotFoundError):
        error = error.__cause__
    if isinstance(error, HTTPError):
        status, headers = error.code, error.headers
    elif hub and isinstance(error, hub.HfHubHTTPError) and error.response is not None:
        status, headers = error.response.status_code, error.response.headers
    else:
        if isinstance(error, URLError):
            error = error.reason
        if isinstance(
            error,
            (
                TimeoutError,
                ConnectionResetError,
                ConnectionAbortedError,
                ConnectionRefusedError,
                BrokenPipeError,
                IncompleteRead,
            ),
        ):
            return 0
        # A Hub read may use either HTTP client. The hub extra is optional.
        for name in ("httpx", "httpx2"):
            client = sys.modules.get(name)
            if client is None:
                continue
            if isinstance(
                error,
                (
                    client.TimeoutException,
                    client.NetworkError,
                    client.RemoteProtocolError,
                ),
            ):
                return 0
            if isinstance(error, client.HTTPStatusError):
                status, headers = error.response.status_code, error.response.headers
                break
        else:
            return None
    if status in (408, 429, 500, 502, 503, 504):
        return _server_delay(headers)
    return None


def retry_hub_read[**P, R](
    read: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Run an idempotent read to completion with bounded, jittered backoff.

    The callable must consume its response before returning. Permanent errors
    and the last failure propagate to the caller with their original traceback.
    """
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            return read(*args, **kwargs)
        except Exception as error:
            delay = _retry_delay(error)
            if delay is None or delay > _MAX_WAIT or attempt == _MAX_ATTEMPTS:
                raise
            delay = max(delay, 2 ** (attempt - 1) * random.uniform(0.8, 1.2))
            logger.warning(
                "Hub read failed (%s), retrying in %.1fs (attempt %d/%d)",
                type(error).__name__,
                delay,
                attempt + 1,
                _MAX_ATTEMPTS,
            )
            time.sleep(delay)
