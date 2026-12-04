"""Unit tests for bounded FloodWaitError backoff and retry logic.

Written with stdlib `unittest` (`IsolatedAsyncioTestCase`) so it runs under
both `python3 -m unittest` and `pytest` without requiring `telethon` or `pytest`.
"""

from __future__ import annotations

import unittest

from telegram_mcp.mcpl.backoff import (
    compute_flood_wait_delay,
    extract_flood_wait_seconds,
    is_flood_wait_error,
    run_with_flood_wait_backoff,
)


class FloodWaitError(Exception):
    """Lightweight stand-in matching Telethon's FloodWaitError shape."""

    def __init__(self, seconds):
        super().__init__(f"A wait of {seconds} seconds is required")
        self.seconds = seconds


class CustomFloodWaitSubclass(FloodWaitError):
    """Subclass to verify MRO-based FloodWaitError detection."""


class TestFloodWaitHelpers(unittest.TestCase):
    def test_detection_and_seconds_extraction(self) -> None:
        self.assertTrue(is_flood_wait_error(FloodWaitError(5)))
        self.assertTrue(is_flood_wait_error(CustomFloodWaitSubclass(12)))
        self.assertFalse(is_flood_wait_error(RuntimeError("not flood")))

        self.assertEqual(extract_flood_wait_seconds(FloodWaitError(5)), 5.0)
        self.assertEqual(extract_flood_wait_seconds(FloodWaitError(0)), 0.0)
        self.assertEqual(extract_flood_wait_seconds(FloodWaitError(-3)), 0.0)
        self.assertEqual(extract_flood_wait_seconds(FloodWaitError(2.5)), 2.5)

        # Unusable `seconds` values fail closed to None
        for bad in (None, True, False, "abc", float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                self.assertIsNone(extract_flood_wait_seconds(FloodWaitError(bad)))
        self.assertIsNone(extract_flood_wait_seconds(RuntimeError("boom")))

    def test_compute_flood_wait_delay(self) -> None:
        self.assertEqual(compute_flood_wait_delay(4.0), 4.0)
        self.assertEqual(compute_flood_wait_delay(4.0, extra_backoff_seconds=1.5), 5.5)
        self.assertEqual(
            compute_flood_wait_delay(
                4.0, attempt=2, extra_backoff_seconds=0.5, jitter_fn=lambda a: 0.25 * (a + 1)
            ),
            5.25,
        )
        # Negative or non-finite jitter is ignored (never reduces Telegram's required wait)
        self.assertEqual(compute_flood_wait_delay(4.0, jitter_fn=lambda _: -10.0), 4.0)
        self.assertEqual(compute_flood_wait_delay(4.0, jitter_fn=lambda _: float("nan")), 4.0)

        with self.assertRaises(ValueError):
            compute_flood_wait_delay(-1.0)
        with self.assertRaises(ValueError):
            compute_flood_wait_delay(float("inf"))
        with self.assertRaises(ValueError):
            compute_flood_wait_delay(1.0, extra_backoff_seconds=-0.1)


class TestFloodWaitBackoffExecution(unittest.IsolatedAsyncioTestCase):
    async def test_succeeds_without_sleeping_when_no_error(self) -> None:
        sleeps: list[float] = []
        calls = 0

        async def op():
            nonlocal calls
            calls += 1
            return "ok"

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        result = await run_with_flood_wait_backoff(op, sleep_fn=fake_sleep)
        self.assertEqual(result, "ok")
        self.assertEqual(calls, 1)
        self.assertEqual(sleeps, [])

    async def test_retries_transient_flood_wait_and_sleeps_requested_duration(self) -> None:
        sleeps: list[float] = []
        attempts = 0
        waits = [2, 5]

        async def op():
            nonlocal attempts
            attempts += 1
            if attempts <= len(waits):
                raise FloodWaitError(waits[attempts - 1])
            return f"sent-on-{attempts}"

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        result = await run_with_flood_wait_backoff(
            op,
            max_retries=3,
            max_wait_seconds=30.0,
            extra_backoff_seconds=0.5,
            jitter_fn=lambda attempt: 0.25 * attempt,
            sleep_fn=fake_sleep,
        )
        self.assertEqual(result, "sent-on-3")
        self.assertEqual(attempts, 3)
        # Attempt 0: 2 + 0.5 + 0.0 = 2.5; Attempt 1: 5 + 0.5 + 0.25 = 5.75
        self.assertEqual(sleeps, [2.5, 5.75])

    async def test_exhausts_max_retries_and_reraises_last_error(self) -> None:
        sleeps: list[float] = []
        attempts = 0

        async def op():
            nonlocal attempts
            attempts += 1
            raise FloodWaitError(attempts)

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        with self.assertRaises(FloodWaitError) as ctx:
            await run_with_flood_wait_backoff(op, max_retries=2, sleep_fn=fake_sleep)

        self.assertEqual(ctx.exception.seconds, 3)
        self.assertEqual(attempts, 3)  # 1 initial + 2 retries
        self.assertEqual(sleeps, [1.0, 2.0])

    async def test_fails_fast_when_single_wait_exceeds_ceiling(self) -> None:
        sleeps: list[float] = []
        attempts = 0

        async def op():
            nonlocal attempts
            attempts += 1
            raise FloodWaitError(3600)

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        with self.assertRaises(FloodWaitError) as ctx:
            await run_with_flood_wait_backoff(
                op, max_retries=3, max_wait_seconds=30.0, sleep_fn=fake_sleep
            )

        self.assertEqual(ctx.exception.seconds, 3600)
        self.assertEqual(attempts, 1)
        self.assertEqual(sleeps, [], "must fail fast without sleeping or truncating a 3600s wait")

    async def test_fails_fast_when_cumulative_wait_budget_would_be_exceeded(self) -> None:
        sleeps: list[float] = []
        waits = [20, 20, 25]
        attempts = 0

        async def op():
            nonlocal attempts
            w = waits[attempts]
            attempts += 1
            raise FloodWaitError(w)

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        with self.assertRaises(FloodWaitError) as ctx:
            await run_with_flood_wait_backoff(
                op,
                max_retries=5,
                max_wait_seconds=30.0,
                max_total_wait_seconds=60.0,
                sleep_fn=fake_sleep,
            )

        self.assertEqual(ctx.exception.seconds, 25)
        self.assertEqual(attempts, 3)
        self.assertEqual(sleeps, [20.0, 20.0])

    async def test_zero_max_retries_never_sleeps(self) -> None:
        sleeps: list[float] = []

        async def op():
            raise FloodWaitError(1)

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        with self.assertRaises(FloodWaitError):
            await run_with_flood_wait_backoff(op, max_retries=0, sleep_fn=fake_sleep)
        self.assertEqual(sleeps, [])

    async def test_non_flood_wait_exception_propagates_immediately(self) -> None:
        sleeps: list[float] = []
        attempts = 0

        async def op():
            nonlocal attempts
            attempts += 1
            raise ValueError("invalid peer")

        async def fake_sleep(s: float) -> None:
            sleeps.append(s)

        with self.assertRaisesRegex(ValueError, "invalid peer"):
            await run_with_flood_wait_backoff(op, max_retries=3, sleep_fn=fake_sleep)
        self.assertEqual(attempts, 1)
        self.assertEqual(sleeps, [])

    async def test_invalid_configuration_raises_value_error(self) -> None:
        async def noop():
            return None

        with self.assertRaises(ValueError):
            await run_with_flood_wait_backoff(noop, max_retries=-1)
        with self.assertRaises(ValueError):
            await run_with_flood_wait_backoff(noop, max_wait_seconds=-1.0)
        with self.assertRaises(ValueError):
            await run_with_flood_wait_backoff(noop, max_total_wait_seconds=float("nan"))


if __name__ == "__main__":
    unittest.main()
