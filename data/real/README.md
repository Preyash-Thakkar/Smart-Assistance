# Real utterance collection

The 1,543-row test split is synthetic (50 paraphrases per source complaint), so
the recorded 89.50% macro-F1 is an **upper bound**. The only number that
estimates production accuracy comes from utterances that never entered the
paraphrase pipeline.

## Format

One JSON object per line, in `data/real/utterances.jsonl`:

```jsonl
{"text": "everything sounds muffled and dull", "intent_code": "SOUND_MUFFLED_DULL"}
{"text": "there is a whistling when I talk", "intent_code": "FEEDBACK_WHISTLING"}
{"text": "people's voices are too quiet", "intent_code": "SPEECH_TOO_SOFT"}
```

`text` is the raw user wording, **before** any spelling or grammar cleanup.
`intent_code` must be one of the 31 codes in `data/processed/label_map.json`.

## Labelling rules

* One intent per row. If an utterance reports two symptoms, label the one the
  user would want fixed first and note the second in a `note` field (ignored by
  the evaluator) — multi-symptom behaviour is a separate product decision.
* Do not paraphrase. Copy the utterance verbatim, including typos and ASR
  errors; that is the input the model will actually see.
* If an utterance is out of scope ("battery dies"), skip it — there is no
  `OUT_OF_SCOPE` class yet.
* Do not add rows you also intend to train on. This file is a one-way holdout.

## How much

| Goal | Rows |
|---|---|
| Smoke check, find obvious breakage | 30–50 |
| Rough accuracy estimate (±8 pts) | 100–150 |
| Per-class F1 you can trust | ≥20 per intent, so 600+ |

Include the weak classes deliberately: `NOISE_BACKGROUND_RESTAURANT`,
`SOUND_TOO_MUCH_BASS`, `SPEECH_TOO_SOFT`, `SPEECH_WHISPER_DISTANT_SOFT`.

## Run

```bash
python scripts/eval_real.py --dataset file --data data/real/utterances.jsonl
```

Reports accuracy, macro-F1, per-class F1, the clarification split at the
current threshold, latency percentiles and every misclassified row, and writes
`evaluation/real_check.json`. Use those confidences to set
`CONFIG_ASSIST_THRESHOLD` from data instead of the current 0.40 default.
