"""Extract one JSON object; do not silently accept ambiguous or malformed responses."""

import json
from typing import Any


class JSONResponseError(ValueError):
    pass


class EmptyModelResponse(JSONResponseError):
    pass


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise JSONResponseError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise JSONResponseError(f"Invalid JSON number: {value}")


def parse_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise JSONResponseError("Expected text containing a JSON object")
    if not text.strip():
        raise EmptyModelResponse("The model returned an empty response")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    positions = [i for i, char in enumerate(text) if char in "{["]
    if not positions:
        raise JSONResponseError("No JSON object found in the model response")
    try:
        value, end = decoder.raw_decode(text, positions[0])
    except json.JSONDecodeError as exc:
        raise JSONResponseError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    if not isinstance(value, dict):
        raise JSONResponseError("Expected a JSON object, not an array")
    # Ignore trailing explanation but reject a second parseable object/array.
    for index in range(end, len(text)):
        if text[index] in "{[":
            try:
                decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                continue
            raise JSONResponseError("Ambiguous response: more than one JSON value")
    return value


# Public names used by programmatic consumers.
LLMJsonError = JSONResponseError
parse_llm_json = parse_json_object
