"""Input guards for the Config Assist API.

All three guards are deliberately narrow. They exist to stop the failure modes
found in the API smoke test, not to second-guess the classifier:

* ``clean_text`` rejects blank input, so the service cannot act on ``""``
  (it used to return a low-confidence guess for an empty request).
* ``has_negated_symptom`` flags phrasings like "it is not too loud", where the
  classifier reads the symptom and ignores the negation: "it is not too loud,
  but speech is muffled" was predicted as ``SPEECH_POOR_QUALITY`` at 69.4%
  confidence and auto-applied.
* ``has_domain_term`` declines prompts with no hearing-aid vocabulary. The
  classifier is a closed 31-class model, so out-of-scope text still gets a
  confident-looking label: "can you recommend a good restaurant" maps to
  ``NOISE_BACKGROUND_RESTAURANT`` at 95%, "set an alarm for 7am" to
  ``LOUDNESS_ALARMS_CRYING_LOUD``. A lexical domain check refuses 90% of such
  probes while refusing 0% of valid complaints (val and test splits).

Low confidence is *not* treated as out of scope: an in-scope complaint the
model is unsure about is sent to clarification, because refusing a real
complaint is the more expensive mistake.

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


# Vocabulary of the 31-intent taxonomy. A prompt with none of these words is
# out of scope for a hearing-aid sound assistant ("my battery dies", "what's
# the weather"). Kept deliberately broad: rejecting a valid complaint is
# recoverable (the user rephrases), applying a wrong DSP change is not.
_DOMAIN_TERM = re.compile(
    r"""
    \b(?:
        sound(?:s|ed|ing)? | hear | hears | hearing | heard | aid | aids
      | volume | gain | amplify | amplification
      | loud | louder | loudest | loudly | loudness
      | quiet(?:er|est|ly|ness)? | soft(?:er|est|ly|ness)?
      | nois(?:e|es|y|ier|iest|ily)
      | muffl\w* | dull(?:er|est|ness)? | distort\w* | echo\w*
      | whistl\w* | feedback | squeal\w* | bass\w* | boom\w*
      | tinny | harsh\w* | metallic | hollow | shrill\w* | sharp\w*
      | static | buzz\w* | hum(?:s|ming|med)? | crackl\w* | ring\w* | clarity
      | speech | voice\w* | talk\w* | speak\w* | spoken | conversation\w*
      | whisper\w* | music | song\w* | tv | television
      | audio | tone | robotic | synthetic | lifelike | brightness
      | restaurant\w* | crowd\w* | wind(?:y|s|ier)? | gust\w* | alarm\w* | chew\w*
      | traffic | cars? | bus(?:es)? | road\w* | street\w* | pavement\w*
      | water | fan | ambient | ambience | background | beep\w* | chirp\w*
      | hall\w* | room\w* | acoustic\w* | announcement\w*
      | slam\w* | bang\w* | clank\w* | clink\w* | squeak\w*
      | device\w* | machine\w* | hearin\w*
      | program\w* | setting\w* | microphone | mic | receiver
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


def has_domain_term(text: str) -> bool:
    """True when the text mentions a hearing-aid / sound concept.

    A False result means the request is outside the 31-intent taxonomy, so the
    service should decline rather than guess an intent.
    """
    return bool(_DOMAIN_TERM.search(text))


def decide_route(
    text: str,
    confidence: float,
    threshold: float = 0.40,
    domain_guard: bool = True,
    negation_guard: bool = True,
) -> tuple[str, str | None]:
    """Map a prediction to ``(status, reason)``.

    ``status`` is ``ok``, ``needs_clarification`` or ``out_of_scope``. Only a
    missing domain term means out of scope; low confidence on an in-scope
    complaint asks for a rephrase instead of refusing it.
    """
    if domain_guard and not has_domain_term(text):
        return "out_of_scope", "no_domain_term"
    if negation_guard and has_negated_symptom(text):
        return "needs_clarification", "negation"
    if confidence < threshold:
        return "needs_clarification", "low_confidence"
    return "ok", None
