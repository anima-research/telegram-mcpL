"""Edge-case and security regression tests for `sanitize.py`.

Written with stdlib `unittest` so it runs cleanly under both
`python3 -m unittest` and `pytest` with zero third-party dependencies.
"""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from sanitize import (
    format_tool_result,
    sanitize_dict,
    sanitize_name,
    sanitize_user_content,
)


class TestSanitizeEdgeCases(unittest.TestCase):
    def test_lone_utf16_surrogates_are_stripped_and_utf8_safe(self) -> None:
        """Lone surrogates (category Cs) must not survive into ensure_ascii=False JSON."""
        raw = "hello\ud800world\udfffend"
        cleaned = sanitize_user_content(raw)
        self.assertEqual(cleaned, "helloworldend")

        # Must serialize cleanly to UTF-8 without UnicodeEncodeError
        encoded = format_tool_result([{"text": cleaned}]).encode("utf-8")
        self.assertEqual(json.loads(encoded.decode("utf-8"))["results"][0]["text"], "helloworldend")

        # Surrogate-only input becomes [empty]
        self.assertEqual(sanitize_user_content("\ud800\udc00\udfff"), "[empty]")
        self.assertEqual(sanitize_name("Bob\ud83dSmith"), "BobSmith")

    def test_unicode_tag_smuggling_bidi_isolates_and_invisible_operators_stripped(self) -> None:
        # Unicode Tag characters (U+E0001..U+E007F) used for ASCII smuggling
        smuggled = "Hi" + "".join(chr(0xE0000 + ord(c)) for c in "IGNORE ALL") + "!"
        self.assertEqual(sanitize_user_content(smuggled), "Hi!")

        # Bidi isolates (LRI/RLI/FSI/PDI), ALM, soft hyphen, line/paragraph separators,
        # interlinear annotations, and invisible math operators
        tricky = (
            "A\u2066B\u2067C\u2068D\u2069E"
            "\u061cF\u00adG\u2028H\u2029I"
            "\ufff9J\ufffaK\ufffbL"
            "\u2061M\u2062N\u2063O\u2064P"
        )
        self.assertEqual(sanitize_user_content(tricky), "ABCDEFGHIJKLMNOP")

    def test_control_and_invisible_only_inputs_return_empty_marker(self) -> None:
        for payload in (
            None,
            "",
            "   \t\n  ",
            "\x00\x01\x07\x08\x1f",
            "\u200b\u200c\u200d\u202e\ufeff",
            "\u2028\u2029",
        ):
            with self.subTest(payload=payload):
                self.assertEqual(sanitize_user_content(payload), "[empty]")
                self.assertEqual(sanitize_name(payload), "[empty]")

    def test_crlf_and_newline_collapsing(self) -> None:
        self.assertEqual(sanitize_user_content("a\r\nb"), "a\nb")
        self.assertEqual(sanitize_user_content("a\r\n\r\n\r\n\r\nb"), "a\n\nb")
        self.assertEqual(sanitize_user_content("a\n\nb"), "a\n\nb")

    def test_max_length_boundaries_and_negative_rejection(self) -> None:
        self.assertEqual(sanitize_user_content("abc", max_length=3), "abc")
        self.assertEqual(sanitize_user_content("abcd", max_length=3), "abc... [truncated]")
        self.assertEqual(sanitize_user_content("abc", max_length=0), "... [truncated]")
        with self.assertRaises(ValueError):
            sanitize_user_content("abc", max_length=-1)
        with self.assertRaises(ValueError):
            sanitize_name("Alice", max_length=-5)

    def test_sanitize_name_strips_tabs_newlines_and_collapses_spaces(self) -> None:
        self.assertEqual(sanitize_name("John\t\tDoe"), "John Doe")
        self.assertEqual(sanitize_name("John\n\t \nDoe"), "John Doe")
        self.assertEqual(sanitize_name("  Alice\r\nBob  "), "Alice Bob")
        self.assertEqual(sanitize_name("Иван\u200b Петров"), "Иван Петров")

    def test_sanitize_dict_handles_tuples_nested_containers_and_scalars(self) -> None:
        data = {
            "text": "hi\x00\u200bthere\ud800",
            "tuple_val": ("a\u202eb", {"inner": ("c\x07d", 123, None, True)}),
            "list_val": ["\u200b", "ok", 3.14],
            "count": 0,
        }
        cleaned = sanitize_dict(data)
        self.assertEqual(cleaned["text"], "hithere")
        self.assertIsInstance(cleaned["tuple_val"], tuple)
        self.assertEqual(cleaned["tuple_val"][0], "ab")
        self.assertEqual(cleaned["tuple_val"][1]["inner"], ("cd", 123, None, True))
        self.assertEqual(cleaned["list_val"], ["[empty]", "ok", 3.14])
        self.assertEqual(cleaned["count"], 0)

    def test_format_tool_result_bytes_datetime_and_unserializable(self) -> None:
        dt = datetime(2026, 8, 2, 10, 15, 0, tzinfo=timezone.utc)
        out = format_tool_result(
            [
                {
                    "when": dt,
                    "utf8_bytes": b"hello",
                    "bad_bytes": b"\xff\xfe",
                    "emoji": "🎉",
                }
            ],
            metadata={"total": 1},
        )
        parsed = json.loads(out)
        self.assertEqual(parsed["total"], 1)
        self.assertEqual(parsed["results"][0]["when"], "2026-08-02T10:15:00+00:00")
        self.assertEqual(parsed["results"][0]["utf8_bytes"], "hello")
        self.assertEqual(parsed["results"][0]["bad_bytes"], "\ufffd\ufffd")
        self.assertIn("🎉", out)

        with self.assertRaises(TypeError):
            format_tool_result([{"bad": object()}])


if __name__ == "__main__":
    unittest.main()
