"""Binary values over JSON: the `_bytes` envelope.

JSON has no bytes type, so an image, audio clip or any raw payload travels as

    {"_bytes": "<base64>"}

Anywhere inside `data` (or an item of a batch) that object arrives in the model's predict() as real
`bytes`. A model that returns `bytes` is answered with the same envelope. Nothing else changes: a
dict that has other keys besides `_bytes` is left alone. Bad base64 is the caller's mistake and
raises ValidationError (HTTP 400).
"""
from __future__ import annotations

import base64
import binascii
from typing import Any

from serveasy.domain.validation.base import ValidationError

KEY = "_bytes"


def decode_bytes(value: Any) -> Any:
    """Replace every {"_bytes": base64} object inside `value` with bytes."""
    if isinstance(value, dict):
        if set(value) == {KEY} and isinstance(value[KEY], str):
            try:
                return base64.b64decode(value[KEY], validate=True)
            except (binascii.Error, ValueError) as e:
                raise ValidationError(f"{KEY} is not valid base64: {e}") from e
        return {k: decode_bytes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_bytes(v) for v in value]
    return value


def encode_bytes(value: Any) -> Any:
    """Replace every bytes value inside `value` with its {"_bytes": base64} envelope."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        return {k: encode_bytes(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_bytes(v) for v in value]
    return value
