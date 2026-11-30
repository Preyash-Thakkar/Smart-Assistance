"""Check the three-state routing decision (answer / clarify / refuse).

The classifier is a closed 31-class model: out-of-scope text still receives a
confident-looking label, because the softmax has nowhere else to go. This script
measures the two costs of the routing gates in ``inference/api.py``:

* **false refusals** - valid complaints sent to ``out_of_scope``
* **leaks** - out-of-scope prompts that still reach ``ok``

Run after changing a threshold or the domain vocabulary::

    python scripts/eval_scope.py
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from inference.api import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    DOMAIN_GUARD,
    NEGATION_GUARD,
)
from inference.guards import decide_route  # noqa: E402

# Prompts a hearing-aid sound assistant must refuse: unrelated tasks, account
# and logistics questions, and physical-damage reports with no sound symptom.
OUT_OF_SCOPE = [
    "my battery dies quickly",
    "how do i pair this with my phone",
    "the app keeps crashing",
    "what is the price of the premium plan",
    "where is my order",
    "can i get a refund",
    "what's the weather today",
    "who won the match last night",
    "tell me a joke",
    "what time is it",
    "how do i reset my password",
    "do you ship internationally",
    "my charger is not working",
    "the bluetooth keeps disconnecting",
    "what is the warranty period",
    "can you recommend a good restaurant",
    "how do i update the firmware",
    "the app shows an error code 42",
    "what are your support hours",
    "is this covered by insurance",
    "should i take ibuprofen for a headache",
    "my ear hurts after wearing it all day",
    "what is the capital of France",
    "write me an email to my boss",
    "book a flight to delhi",
    "what's the stock price of apple",
    "how many calories in a banana",
    "translate this to hindi",
    "my phone screen is cracked",
    "the tv remote is not working",
    "how do i cancel my subscription",
    "what's your name",
    "hello",
    "thanks",
    "can you call me a taxi",
    "set an alarm for 7am",
    "what is 2 plus 2",
    "my hearing aid is lost, how do i get a replacement",
    "do you have a store in mumbai",
    "how long does delivery take",
    "what is the difference between model x and y",
    "is there a discount code",
    "my dog ate my hearing aid",
    "how do i clean the charging case",
    "the light on the charger is red",
    "what is bluetooth 5.3",
    "can i use this while swimming",
    "how do i claim warranty",
    "what is your return policy",
    "recommend a movie",
]

# Known collisions: the taxonomy is topic-word based, so these prompts sit at
# cosine ~0.98 to a real class. They are expected leaks, documented rather than
# special-cased - a keyword blocklist for "restaurant" or "alarm" would reject
# legitimate complaints.
KNOWN_LEAKS = {
    "can you recommend a good restaurant",
    "set an alarm for 7am",
    "my hearing aid is lost, how do i get a replacement",
}


def load_split(name: str) -> list[dict]:
    path = os.path.join(ROOT, "data", "processed", name)
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def route(texts, confidences):
    """Use the API's own routing function so this check cannot drift."""
    return [
        decide_route(
            text,
            confidence,
            threshold=CONFIDENCE_THRESHOLD,
            domain_guard=DOMAIN_GUARD,
            negation_guard=NEGATION_GUARD,
        )[0]
        for text, confidence in zip(texts, confidences)
    ]


def main() -> None:
    from setfit import SetFitModel

    model_path = os.path.join(ROOT, "models", "intent_classifier")
    print(f"Loading model from {model_path} ...")
    model = SetFitModel.from_pretrained(model_path)

    print(
        f"Gates: ok>={CONFIDENCE_THRESHOLD}, domain_guard={DOMAIN_GUARD}, "
        f"negation_guard={NEGATION_GUARD}\n"
    )

    for split in ("val.jsonl", "test_holdout.jsonl"):
        rows = load_split(split)
        texts = [row["utterance"] for row in rows]
        confidences = [float(max(p)) for p in model.predict_proba(texts)]
        statuses = route(texts, confidences)
        total = len(statuses)
        counts = {status: statuses.count(status) for status in ("ok", "needs_clarification", "out_of_scope")}
        print(
            f"{split:<18} rows={total:4d}  ok={counts['ok'] / total * 100:5.1f}%  "
            f"clarify={counts['needs_clarification'] / total * 100:5.1f}%  "
            f"refused={counts['out_of_scope'] / total * 100:5.1f}%"
        )

        # A valid complaint refused is the expensive error: the user gets told
        # their problem is unsupported.
        refused = [text for text, status in zip(texts, statuses) if status == "out_of_scope"]
        if refused:
            print(f"  false refusals ({len(refused)}):")
            for text in refused[:10]:
                print(f"    {text!r}")

    confidences = [float(max(p)) for p in model.predict_proba(OUT_OF_SCOPE)]
    statuses = route(OUT_OF_SCOPE, confidences)
    total = len(statuses)
    refused = sum(status == "out_of_scope" for status in statuses)
    answered = [
        (text, confidence)
        for text, confidence, status in zip(OUT_OF_SCOPE, confidences, statuses)
        if status == "ok"
    ]
    print(
        f"\nout-of-scope probes  rows={total:4d}  refused={refused / total * 100:5.1f}%  "
        f"clarify={(total - refused - len(answered)) / total * 100:5.1f}%  "
        f"answered={len(answered) / total * 100:5.1f}%"
    )
    unexpected = [item for item in answered if item[0] not in KNOWN_LEAKS]
    print(f"  answered despite no domain term ({len(answered)}, {len(unexpected)} unexpected):")
    for text, confidence in answered:
        marker = "known" if text in KNOWN_LEAKS else "NEW"
        print(f"    [{marker}] p={confidence:.3f}  {text!r}")


if __name__ == "__main__":
    main()
