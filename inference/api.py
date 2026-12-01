"""FastAPI inference service for the hearing-aid Config Assist model.

Request::

    POST /predict
    {"text": "soft sounds are too quiet", "device_id": 6}

The classifier predicts an ``intent_code``; the service then finds the DSP
payload for that intent and device.  P0 adds deterministic device-aware
selection so a generic record cannot shadow a device-specific record.

Every response carries a non-null ``message`` for the client to display, plus a
``status`` of ``ok``, ``needs_clarification``, ``out_of_scope`` or
``unsupported_for_device``. Only ``ok`` includes ``dsp_actions``.
"""

from __future__ import annotations

import json
import os
import time

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, field_validator
from setfit import SetFitModel

try:  # imported as ``inference.api`` (uvicorn / tests)
    from inference.guards import clean_text, decide_route
except ImportError:  # run as ``python inference/api.py``
    from guards import clean_text, decide_route

MODEL_PATH = os.environ.get("CONFIG_ASSIST_MODEL", os.path.join("models", "intent_classifier"))
DB_PATH = os.environ.get("CONFIG_ASSIST_DB", os.path.join("data", "processed", "complains_cleaned.json"))
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIG_ASSIST_THRESHOLD", "0.40"))
# "not too loud, but muffled" is auto-applied without this guard.
NEGATION_GUARD = os.environ.get("CONFIG_ASSIST_NEGATION_GUARD", "1") != "0"
# Decline prompts with no hearing-aid vocabulary instead of guessing an intent.
DOMAIN_GUARD = os.environ.get("CONFIG_ASSIST_DOMAIN_GUARD", "1") != "0"

MESSAGES = {
    "needs_clarification": (
        "I'm not sure I understood that. Could you describe the sound problem "
        "in a few more words?"
    ),
    "out_of_scope": (
        "Sorry, I can only help with hearing-aid sound problems - for example "
        "loudness, background noise, muffled or distorted sound, speech "
        "clarity, your own voice, or whistling. Could you describe what you "
        "are hearing?"
    ),
    "unsupported_for_device": (
        "I understood the problem, but I don't have an automatic adjustment for "
        "it yet. Please contact support."
    ),
}

app = FastAPI(title="WeHear Config Assist AI")

print(f"Loading model from {MODEL_PATH} ...")
model = SetFitModel.from_pretrained(MODEL_PATH)

print(f"Loading DSP database from {DB_PATH} ...")
with open(DB_PATH, "r", encoding="utf-8") as handle:
    database = json.load(handle)

# Device ids that actually appear in the DSP records. Anything else is a client
# bug (typo, stale id) and would otherwise fall back silently to a generic
# payload or to "no mapping".
KNOWN_DEVICES = sorted(
    {device for record in database for device in (record.get("devices") or [])}
)


class ComplaintRequest(BaseModel):
    text: str
    device_id: int

    @field_validator("device_id")
    @classmethod
    def _known_device(cls, value: int) -> int:
        if value not in KNOWN_DEVICES:
            raise ValueError(
                f"unknown device_id {value}; known device ids are {KNOWN_DEVICES}"
            )
        return value

    @field_validator("text")
    @classmethod
    def _require_text(cls, value: str) -> str:
        return clean_text(value)


def select_solution(intent: str, device_id: int) -> tuple[list | None, str, int]:
    """Pick the most specific DSP record for an intent/device pair."""

    candidates = [doc for doc in database if doc.get("intent_code") == intent]
    exact = [doc for doc in candidates if device_id in (doc.get("devices") or [])]
    generic = [doc for doc in candidates if not doc.get("devices")]

    if exact:
        record = exact[0]
        return record.get("complaint_solution", []), "exact_device_match", len(candidates)
    if generic:
        record = generic[0]
        return record.get("complaint_solution", []), "generic_record", len(candidates)
    return None, "no_match", len(candidates)


@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    """Opening the bare host in a browser should not 404."""
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Browsers request this automatically; answer quietly."""
    return Response(status_code=204)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "database": DB_PATH,
        "records": len(database),
        "labels": len(getattr(model, "labels", [])),
        "devices": KNOWN_DEVICES,
    }


def predict_core(text: str, device_id: int) -> dict:
    """Classify one utterance and resolve its DSP payload.

    Shared by ``POST /predict`` and the OpenAI-compatible chat endpoint.
    """
    prediction = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    confidence = float(max(probabilities))

    status, reason = decide_route(
        text,
        confidence,
        threshold=CONFIDENCE_THRESHOLD,
        domain_guard=DOMAIN_GUARD,
        negation_guard=NEGATION_GUARD,
    )

    if status == "ok":
        solution, selection, candidate_count = select_solution(prediction, device_id)
        if solution:
            dsp_actions = solution
            # Always return user-facing text, even when the answer is a payload.
            # Clients that render only ``message`` used to show nothing here.
            message = solution[0].get("solution", "").strip() or "Adjustment applied."
        else:
            # Understood the complaint, but this device has no matching record.
            # Do not report success with an empty payload.
            status, reason = "unsupported_for_device", "no_device_mapping"
            dsp_actions = None
            message = MESSAGES[status]
    else:
        # Never return an applicable payload when we are not answering.
        solution, selection, candidate_count = None, "not_applied", 0
        dsp_actions = None
        message = MESSAGES[status]

    return {
        "user_input": text,
        "device_id": device_id,
        "status": status,
        "message": message,
        # Do not expose a guessed intent for a refused prompt; the app should
        # only ever show a clarification or the refusal message.
        "predicted_intent": prediction if status != "out_of_scope" else None,
        "confidence_percent": round(confidence * 100, 2),
        "needs_clarification": status == "needs_clarification",
        "clarification_reason": reason,
        "selection_reason": selection,
        "candidate_records": candidate_count,
        "dsp_actions": dsp_actions,
    }


@app.post("/predict")
def predict_intent(request: ComplaintRequest) -> dict:
    return predict_core(request.text, request.device_id)


# --- OpenAI-compatible chat endpoint -------------------------------------
#
# Chat clients (mobile SDKs, Open WebUI, LibreChat, Ollama-style tooling) probe
# ``GET /v1/models`` and post to ``/v1/chat/completions``. They expect the reply
# in ``choices[0].message.content``, not in a top-level ``message`` field, so
# without this shim the app shows nothing or an error.
#
# ``device_id`` is not part of the OpenAI schema: send it as a body field or an
# ``X-Device-Id`` header, otherwise CONFIG_ASSIST_DEFAULT_DEVICE is used.

DEFAULT_DEVICE = int(os.environ.get("CONFIG_ASSIST_DEFAULT_DEVICE", "6"))
MODEL_ID = os.environ.get("CONFIG_ASSIST_MODEL_ID", "wehhear-config-assist")


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "allow"}

    model: str = MODEL_ID
    messages: list[dict]
    device_id: int | None = None
    stream: bool = False


def _last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):  # multimodal content parts
            return " ".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content or "")
    return ""


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "wehhear",
            }
        ],
    }


@app.get("/v1/models/{model_id}")
def get_model(model_id: str) -> dict:
    return {"id": model_id, "object": "model", "created": 0, "owned_by": "wehhear"}


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest, x_device_id: str | None = Header(default=None)):
    text = _last_user_text(request.messages)
    try:
        device_id = int(x_device_id) if x_device_id else (request.device_id or DEFAULT_DEVICE)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail=f"device id must be an integer; known ids are {KNOWN_DEVICES}",
        )
    if device_id not in KNOWN_DEVICES:
        raise HTTPException(
            status_code=422,
            detail=f"unknown device_id {device_id}; known device ids are {KNOWN_DEVICES}",
        )

    if not text.strip():
        # Same contract as /predict: refuse to guess on empty input.
        raise HTTPException(status_code=422, detail="messages contain no user text")

    result = predict_core(text, device_id)
    completion_id = f"chatcmpl-{abs(hash((text, device_id))) & 0xFFFFFFFF:08x}"
    created = int(time.time())

    if request.stream:
        def event_stream():
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": result["message"]}, "finish_reason": None}
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["message"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": len(text.split()), "completion_tokens": 0, "total_tokens": len(text.split())},
        # Structured result so the app can still apply the DSP payload.
        "wehhear": result,
    }


if __name__ == "__main__":
    import uvicorn

    print("\n--- Config Assist API ---")
    print("Open http://localhost:8000/docs to test.")
    uvicorn.run(app, host="0.0.0.0", port=8000)
