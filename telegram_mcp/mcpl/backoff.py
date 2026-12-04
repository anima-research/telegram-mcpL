"""Bounded FloodWait backoff for Telegram RPC calls.

Telegram responds to rate-limited API calls with `FloodWaitError(seconds=N)`.
Short waits can be retried transparently after sleeping `N` seconds; excessive
waits (e.g. hours-long bans) MUST fail fast rather than hanging the MCP loop or
truncating the sleep and retrying early (which causes Telegram to extend bans).

This module has zero third-party imports so it works identically with live
Telethon `FloodWaitError` instances and lightweight stubs in unit tests.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from typing import TypeVar

log = logging.getLogger("telegram_mcp.mcpl")

T = TypeVar("T")

DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_WAIT_SECONDS = 30.0
DEFAULT_MAX_TOTAL_WAIT_SECONDS = 60.0


def is_flood_wait_error(exc: BaseException) -> bool:
    """Return True if `exc` is a Telethon `FloodWaitError` (or compatible duck-type)."""
    return any(cls.__name__ == "FloodWaitError" for cls in type(exc).__mro__)


def extract_flood_wait_seconds(exc: BaseException) -> float | None:
    """Extract a finite non-negative wait duration in seconds from a FloodWaitError.

    Returns None if `exc` is not a FloodWaitError or carries no usable `seconds`.
    """
    if not is_flood_wait_error(exc):
        return None
    raw = getattr(exc, "seconds", None)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def compute_flood_wait_delay(
    wait_seconds: float,
    *,
    attempt: int = 0,
    extra_backoff_seconds: float = 0.0,
    jitter_fn: Callable[[int], float] | None = None,
) -> float:
    """Compute the sleep duration for a FloodWait retry.

    Always sleeps at least `wait_seconds` (never truncating Telegram's requested
    wait, which would worsen rate limiting), plus any configured safety margin
    or jitter.
    """
    if not math.isfinite(wait_seconds) or wait_seconds < 0:
        raise ValueError(f"wait_seconds must be finite and non-negative, got {wait_seconds!r}")
    if extra_backoff_seconds < 0 or not math.isfinite(extra_backoff_seconds):
        raise ValueError(
            f"extra_backoff_seconds must be finite and non-negative, got {extra_backoff_seconds!r}"
        )
    jitter = 0.0
    if jitter_fn is not None:
        raw_jitter = float(jitter_fn(attempt))
        if math.isfinite(raw_jitter) and raw_jitter > 0:
            jitter = raw_jitter
    return wait_seconds + extra_backoff_seconds + jitter


async def run_with_flood_wait_backoff(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_wait_seconds: float = DEFAULT_MAX_WAIT_SECONDS,
    max_total_wait_seconds: float = DEFAULT_MAX_TOTAL_WAIT_SECONDS,
    extra_backoff_seconds: float = 0.0,
    jitter_fn: Callable[[int], float] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Execute `coro_factory()` with bounded FloodWaitError retry and backoff.

    - Retries up to `max_retries` times on `FloodWaitError`.
    - Fails fast (re-raises immediately without sleeping) if Telegram's required
      wait exceeds `max_wait_seconds`, or if the cumulative sleep would exceed
      `max_total_wait_seconds`.
    - Never truncates Telegram's requested wait duration.
    - Propagates all non-FloodWait exceptions immediately without retrying.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries!r}")
    if max_wait_seconds < 0 or not math.isfinite(max_wait_seconds):
        raise ValueError(f"max_wait_seconds must be finite and non-negative, got {max_wait_seconds!r}")
    if max_total_wait_seconds < 0 or not math.isfinite(max_total_wait_seconds):
        raise ValueError(
            f"max_total_wait_seconds must be finite and non-negative, got {max_total_wait_seconds!r}"
        )

    total_waited = 0.0
    attempt = 0
    while True:
        try:
            return await coro_factory()
        except Exception as exc:
            wait_seconds = extract_flood_wait_seconds(exc)
            if wait_seconds is None:
                raise
            if attempt >= max_retries:
                log.warning(
                    "FloodWaitError (%ss) exhausted %d retries; aborting",
                    wait_seconds,
                    max_retries,
                )
                raise
            if wait_seconds > max_wait_seconds:
                log.warning(
                    "FloodWaitError requires %.1fs > ceiling %.1fs; failing fast",
                    wait_seconds,
                    max_wait_seconds,
                )
                raise
            delay = compute_flood_wait_delay(
                wait_seconds,
                attempt=attempt,
                extra_backoff_seconds=extra_backoff_seconds,
                jitter_fn=jitter_fn,
            )
            if total_waited + delay > max_total_wait_seconds:
                log.warning(
                    "FloodWaitError delay %.1fs would exceed total budget %.1fs "
                    "(already waited %.1fs); failing fast",
                    delay,
                    max_total_wait_seconds,
                    total_waited,
                )
                raise
            total_waited += delay
            attempt += 1
            log.warning(
                "FloodWaitError: sleeping %.2fs before retry %d/%d",
                delay,
                attempt,
                max_retries,
            )
            await sleep_fn(delay)
