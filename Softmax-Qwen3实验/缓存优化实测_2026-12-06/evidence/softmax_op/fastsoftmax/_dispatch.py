"""Offline dispatch-table loading and exact shape lookup."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import torch


_VALID_VARIANTS = {"naive", "block", "warp", "vectorized", "online"}
_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}
_lock = threading.RLock()
_devices: dict[str, dict[str, dict[str, Any]]] = {}
_loaded_path: str | None = None
_environment_checked = False


def _validate_choice(key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"dispatch entry {key!r} must be an object")
    variant = value.get("variant")
    block_size = value.get("block_size", 256)
    if variant not in _VALID_VARIANTS:
        raise ValueError(
            f"dispatch entry {key!r} has invalid variant {variant!r}; "
            f"expected one of {sorted(_VALID_VARIANTS)}"
        )
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 32
        or block_size > 1024
        or block_size & (block_size - 1)
    ):
        raise ValueError(
            f"dispatch entry {key!r} block_size must be a power of two in [32, 1024]"
        )
    return {"variant": variant, "block_size": block_size}


def _parse_table(payload: Any) -> dict[str, dict[str, dict[str, Any]]]:
    if not isinstance(payload, dict):
        raise ValueError("dispatch table root must be a JSON object")
    if payload.get("schema_version") != 1:
        raise ValueError("dispatch table schema_version must be 1")
    devices = payload.get("devices")
    if not isinstance(devices, dict):
        raise ValueError("dispatch table must contain a devices object")

    parsed: dict[str, dict[str, dict[str, Any]]] = {}
    for device, entries in devices.items():
        if not isinstance(device, str) or not device:
            raise ValueError("dispatch device names must be non-empty strings")
        if not isinstance(entries, dict):
            raise ValueError(f"dispatch entries for {device!r} must be an object")
        parsed_entries: dict[str, dict[str, Any]] = {}
        for key, value in entries.items():
            if not isinstance(key, str):
                raise ValueError("dispatch keys must be strings")
            parts = key.split(":")
            if len(parts) not in (2, 3) or parts[0] not in _DTYPE_NAMES.values():
                raise ValueError(
                    f"invalid dispatch key {key!r}; expected dtype:N or dtype:M:N"
                )
            try:
                dimensions = [int(part) for part in parts[1:]]
            except ValueError as error:
                raise ValueError(f"dispatch key {key!r} contains a non-integer dimension") from error
            if any(dimension <= 0 for dimension in dimensions):
                raise ValueError(f"dispatch key {key!r} dimensions must be positive")
            parsed_entries[key] = _validate_choice(key, value)
        parsed[device] = parsed_entries
    return parsed


def load_dispatch(path: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    """Load an offline table, or clear the active table when ``path`` is None.

    Format::

        {
          "schema_version": 1,
          "devices": {
            "NVIDIA GeForce RTX 4090": {
              "float16:4096:128": {"variant": "warp", "block_size": 128},
              "float16:128": {"variant": "warp", "block_size": 128}
            }
          }
        }

    Exact ``dtype:M:N`` entries take precedence over optional coarse
    ``dtype:N`` entries. Tables are never reused across device names.
    """

    global _devices, _loaded_path, _environment_checked
    if path is None:
        with _lock:
            _devices = {}
            _loaded_path = None
            _environment_checked = True
        return None

    resolved = Path(path).expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    parsed = _parse_table(payload)
    with _lock:
        _devices = parsed
        _loaded_path = str(resolved)
        _environment_checked = True
    return payload


def clear_dispatch() -> None:
    """Clear the in-memory table and suppress environment auto-loading."""

    load_dispatch(None)


def dispatch_path() -> str | None:
    """Return the currently loaded table path, if any."""

    with _lock:
        return _loaded_path


def _load_environment_once() -> None:
    global _environment_checked
    with _lock:
        if _environment_checked:
            return
        path = os.getenv("FASTSOFTMAX_DISPATCH_PATH")
        # Keep the reentrant lock until the parsed table is published.
        if path:
            load_dispatch(path)
        else:
            _environment_checked = True


def choose(input: torch.Tensor) -> tuple[str, int]:
    _load_environment_once()
    dtype_name = _DTYPE_NAMES[input.dtype]
    cols = input.shape[-1]
    rows = input.numel() // cols
    device_name = torch.cuda.get_device_name(input.device)
    with _lock:
        entries = _devices.get(device_name, {})
        choice = entries.get(f"{dtype_name}:{rows}:{cols}")
        if choice is None:
            choice = entries.get(f"{dtype_name}:{cols}")
        if choice is not None:
            return choice["variant"], choice["block_size"]

    # Safe deterministic fallback: register-resident warp rows up to 1024,
    # shared-memory block rows above that. No timing occurs in this path.
    return ("warp", 128) if cols <= 1024 else ("block", 256)
