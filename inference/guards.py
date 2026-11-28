"""Input guards for the Config Assist API.

Both guards are deliberately narrow. They exist to stop the two failure modes
found in the API smoke test, not to second-guess the classifier:

* ``clean_text`` rejects blank input, so the service cannot act on ``""``
  (it used to return a low-confidence guess for an empty request).
* ``has_negated_symptom`` flags phrasings like "it is not too loud", where the
  classifier reads the symptom and ignores the negation: "it is not too loud,
  but speech is muffled" was predicted as ``SPEECH_POOR_QUALITY`` at 69.4%
  confidence and auto-applied.

The negation match only allows intensifier fillers ("not *too* loud") so that
ordinary complaints such as "I don't like how loud it is" are not caught.
"""

from __future__ import annotations

import re

_NEGATION = (
    r"(?:not|never|no|none|nor|neither|without|hardly|barely"
    r"|isn'?t|aren'?t|wasn'?t|weren'?t|doesn'?t|don'?t|didn'?t)"
)
# Intensifiers and copulas may sit between the negation and the symptom
# ("not *too* loud", "don't *sound* distorted"). "like" is deliberately absent
# so "I don't like how loud it is" is not caught.
_FILLER = (
    r"(?:(?:too|so|very|really|that|quite|as|all|even|much"
    r"|sound|sounds|seem|seems|feel|feels|be|is|are|was|were|get|gets|getting)\s+){0,2}"
)
_SYMPTOM = (
    r"(?:too\s+)?(?:loud|quiet|soft|noisy|muffled|dull|distorted|echo\w*"
    r"|whistl\w*|bass\w*|boomy|tinny|harsh|sharp|metallic|hollow)"
)
_NEGATED_SYMPTOM = re.compile(
    rf"\b{_NEGATION}\s+{_FILLER}{_SYMPTOM}\b", re.IGNORECASE
)


def clean_text(text: str) -> str:
    """Strip surrounding whitespace, rejecting blank input.

    Raises ``ValueError`` so FastAPI answers 422 instead of predicting.
    """
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text must contain at least one non-space character")
    return cleaned


def has_negated_symptom(text: str) -> bool:
    """True when a negation cue modifies a symptom word.

    Examples: "it is not too loud", "isn't really muffled", "no whistling".
    Not matched: "the noise is too loud" (``no`` inside ``noise``),
    "I don't like how loud it is", "I can't hear anything".
    """
    return bool(_NEGATED_SYMPTOM.search(text))
