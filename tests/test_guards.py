"""Tests for the API input guards (no model load, no network).

The negation guard exists because "it is not too loud, but speech is muffled"
was classified as ``SPEECH_POOR_QUALITY`` at 69.4% and auto-applied, i.e. the
classifier read the symptom and dropped the negation.

Run with::

    python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.guards import clean_text, decide_route, has_domain_term, has_negated_symptom  # noqa: E402


class CleanTextTest(unittest.TestCase):
    def test_strips_surrounding_whitespace(self):
        self.assertEqual(clean_text("  too loud  "), "too loud")

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            clean_text("")

    def test_rejects_whitespace_only(self):
        with self.assertRaises(ValueError):
            clean_text("   \n\t ")


class NegatedSymptomTest(unittest.TestCase):
    def test_flags_negated_symptoms(self):
        for text in (
            "it is not too loud, but speech is muffled",
            "the sound isn't loud",
            "no whistling",
            "it was never too loud",
            "they don't sound distorted",
            "not as loud as before",
            "not really muffled",
        ):
            with self.subTest(text=text):
                self.assertTrue(has_negated_symptom(text))

    def test_ignores_plain_complaints(self):
        for text in (
            "everything sounds muffled and dull",
            "too loud",
            "the noise is too loud",  # "no" inside "noise"
            "I don't like how loud it is",
            "I can't hear anything",
            "people's voices are too quiet",
        ):
            with self.subTest(text=text):
                self.assertFalse(has_negated_symptom(text))


class DomainTermTest(unittest.TestCase):
    def test_recognises_valid_complaints(self):
        for text in (
            "everything sounds muffled and dull",
            "the background noise in restaurants is too loud",
            "there is a whistling when I talk",
            "people's voices are too quiet",
            "too much bass",
            "my own voice sounds hollow",
            "the alarm is too loud",
        ):
            with self.subTest(text=text):
                self.assertTrue(has_domain_term(text))

    def test_flags_unrelated_prompts(self):
        for text in (
            "my battery dies quickly",
            "what's the weather today",
            "how do i reset my password",
            "what is the capital of France",
            "hello",
            "how many calories in a banana",
            "please install the software update",  # "soft" inside "software"
            "try again later",  # "gain" inside "again"
        ):
            with self.subTest(text=text):
                self.assertFalse(has_domain_term(text))


class DecideRouteTest(unittest.TestCase):
    def test_routes_ok(self):
        status, reason = decide_route("everything sounds muffled", 0.88)
        self.assertEqual(status, "ok")
        self.assertIsNone(reason)

    def test_routes_out_of_scope(self):
        status, reason = decide_route("what is the weather today", 0.90)
        self.assertEqual(status, "out_of_scope")
        self.assertEqual(reason, "no_domain_term")

    def test_routes_clarify_negation(self):
        status, reason = decide_route("it is not too loud, but speech is muffled", 0.85)
        self.assertEqual(status, "needs_clarification")
        self.assertEqual(reason, "negation")

    def test_routes_clarify_low_confidence(self):
        status, reason = decide_route("too loud", 0.50)
        self.assertEqual(status, "needs_clarification")
        self.assertEqual(reason, "low_confidence")


if __name__ == "__main__":
    unittest.main()
