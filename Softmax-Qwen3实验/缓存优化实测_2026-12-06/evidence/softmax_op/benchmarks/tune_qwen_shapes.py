"""Offline tuning for the exact BF16 row shapes produced by Qwen attention.

This script complements, rather than replaces, ``benchmark_softmax.py``.  It
measures every emitted dispatch key and merges only measured winners into the
device-specific section of ``results/dispatch.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

import fastsoftmax as fs
from benchmarks.common import measure, write_csv


DTYPE_NAME = "bfloat16"
DTYPE = torch.bfloat16
ATTENTION_HEADS = 32
PREFILL_LENGTHS = (128, 256, 512, 1024, 2048, 4096)
BLOCK_SIZES = (128, 256, 512)
BASE_VARIANTS = ("block", "warp", "vectorized")
ATOL = 4e-3
RTOL = 2e-2


@dataclass(frozen=True)
class Shape:
    workload: str
    batch: int
    query_length: int
    key_length: int

    @property
    def rows(self) -> int:
        return self.batch * ATTENTION_HEADS * self.query_length

    @property
    def dispatch_key(self) -> str:
        return f"{DTYPE_NAME}:{self.rows}:{self.key_length}"


def _deduplicate(shapes: Iterable[Shape]) -> list[Shape]:
    unique: dict[tuple[int, int], Shape] = {}
    for shape in shapes:
        key = (shape.rows, shape.key_length)
        if key in unique:
            previous = unique[key]
            unique[key] = Shape(
                workload=f"{previous.workload}+{shape.workload}",
                batch=shape.batch,
                query_length=shape.query_length,
                key_length=shape.key_length,
            )
        else:
            unique[key] = shape
    return list(unique.values())


def full_shapes() -> list[Shape]:
    shapes: list[Shape] = []

    # Prefill: K == Q. Include the long B=1 curve and the requested batch
    # scaling points at Q=512.
    shapes.extend(
        Shape("prefill", batch=1, query_length=length, key_length=length)
        for length in PREFILL_LENGTHS
    )
    shapes.extend(
        Shape("prefill_batch", batch=batch, query_length=512, key_length=512)
        for batch in (2, 4, 8)
    )

    # Decode Q=1, B=1: tune the first 31 tokens after every principal input
    # length, plus every token from 513 through 767. The set removes overlap
    # around the 512 boundary while retaining every requested exact key.
    decode_lengths = {
        base + offset
        for base in PREFILL_LENGTHS
        for offset in range(1, 32)
    }
    decode_lengths.update(512 + offset for offset in range(1, 256))
    shapes.extend(
        Shape("decode_b1", batch=1, query_length=1, key_length=length)
        for length in sorted(decode_lengths)
    )

    # Batched decode at the first 31 lengths after 512. M is respectively
    # 64, 128, and 256 for B=2, 4, and 8.
    shapes.extend(
        Shape("decode_batched", batch=batch, query_length=1, key_length=512 + offset)
        for batch in (2, 4, 8)
        for offset in range(1, 32)
    )
    return _deduplicate(shapes)


def quick_shapes() -> list[Shape]:
    """Small smoke set spanning prefill, decode tails, and large batch M."""

    return _deduplicate(
        [
            Shape("prefill", 1, 128, 128),
            Shape("prefill", 1, 512, 512),
            Shape("prefill_batch", 8, 512, 512),
            Shape("decode_b1", 1, 1, 129),
            Shape("decode_b1", 1, 1, 513),
            Shape("decode_b1", 1, 1, 767),
            Shape("decode_batched", 8, 1, 513),
        ]
    )


def candidates(include_online: bool) -> list[tuple[str, int]]:
    variants = list(BASE_VARIANTS)
    if include_online:
        variants.append("online")
    return [(variant, block_size) for variant in variants for block_size in BLOCK_SIZES if variant != "warp" or block_size <= 256]


def _load_dispatch(path: Path) -> dict:
    if not path.exists():
        return {"schema_version": 1, "devices": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("devices"), dict):
        raise ValueError(
            f"refusing to overwrite incompatible dispatch table {path}; "
            "expected schema_version=1 and a devices object"
        )
    return payload


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def merge_winner(path: Path, device_name: str, key: str, winner: dict) -> None:
    payload = _load_dispatch(path)
    device_entries = payload["devices"].setdefault(device_name, {})
    device_entries[key] = {
        "variant": winner["variant"],
        "block_size": winner["block_size"],
    }
    _write_json_atomic(path, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="run a seven-shape smoke set")
    parser.add_argument("--include-online", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument(
        "--select-by",
        choices=("api_us", "gpu_us"),
        default="api_us",
        help="winner metric; api_us reflects eager application calls (default)",
    )
    parser.add_argument("--output", default="results/qwen_shape_tuning.csv")
    parser.add_argument("--dispatch", default="results/dispatch.json")
    parser.add_argument("--seed", type=int, default=20261205)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen shape tuning requires a CUDA GPU")

    output_path = Path(args.output)
    dispatch_path = Path(args.dispatch)
    shape_list = quick_shapes() if args.quick else full_shapes()
    candidate_list = candidates(args.include_online)
    device_name = torch.cuda.get_device_name()
    raw_rows: list[dict] = []
    torch.manual_seed(args.seed)

    print(
        f"Tuning {len(shape_list)} measured keys on {device_name}; "
        f"{len(candidate_list)} candidates/key, select_by={args.select_by}",
        flush=True,
    )
    for shape_index, shape in enumerate(shape_list, start=1):
        x = torch.randn(shape.rows, shape.key_length, device="cuda", dtype=DTYPE)
        reference = torch.softmax(x, dim=-1, dtype=torch.float32).to(DTYPE)
        shape_rows: list[dict] = []

        # Rotate candidate order deterministically per shape to reduce systematic
        # first/last-candidate effects without compromising reproducibility.
        ordered_candidates = candidate_list.copy()
        random.Random(args.seed + shape.rows * 100_003 + shape.key_length).shuffle(
            ordered_candidates
        )

        for variant, block_size in ordered_candidates:
            def operation(
                variant: str = variant,
                block_size: int = block_size,
            ) -> torch.Tensor:
                return fs.softmax(x, variant=variant, block_size=block_size)

            actual = operation()
            torch.testing.assert_close(
                actual,
                reference,
                atol=ATOL,
                rtol=RTOL,
                equal_nan=True,
                msg=(
                    f"candidate failed for {shape.dispatch_key}: "
                    f"{variant}/{block_size}"
                ),
            )
            del actual
            timing = measure(operation, warmup=args.warmup, repeats=args.repeats)
            effective_variant = "block_fallback" if variant == "warp" and shape.key_length > 1024 else variant
            record = {
                "phase": "qwen_shape_tune",
                "mode": "quick" if args.quick else "full",
                "device": device_name,
                "dtype": DTYPE_NAME,
                "workload": shape.workload,
                "B": shape.batch,
                "H": ATTENTION_HEADS,
                "Q": shape.query_length,
                "K": shape.key_length,
                "M": shape.rows,
                "N": shape.key_length,
                "dispatch_key": shape.dispatch_key,
                "variant": variant,
                "effective_variant": effective_variant,
                "block_size": block_size,
                "candidate_status": "measured_correct",
                "selection_metric": args.select_by,
                **timing,
            }
            record["effective_GBps"] = (
                2 * x.numel() * x.element_size() / record["gpu_us"] / 1000
            )
            raw_rows.append(record)
            shape_rows.append(record)

        winner = min(shape_rows, key=lambda row: (row[args.select_by], row["gpu_us"]))
        for record in shape_rows:
            record["selected"] = record is winner
        write_csv(output_path, raw_rows)
        merge_winner(dispatch_path, device_name, shape.dispatch_key, winner)
        print(
            f"[{shape_index}/{len(shape_list)}] {shape.dispatch_key} "
            f"best={winner['variant']}/{winner['block_size']} "
            f"api={winner['api_us']:.3f}us graph={winner['gpu_us']:.3f}us",
            flush=True,
        )

        # No tensor output or reference survives a shape boundary. This bounds
        # graph-pool/caching-allocator pressure for Q=4096 and B=8 prefill.
        del reference, x, shape_rows
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # Validate the merged table through the same parser used by applications.
    fs.load_dispatch(dispatch_path)
    print(f"Saved raw measurements to {output_path}", flush=True)
    print(f"Merged {len(shape_list)} measured keys into {dispatch_path}", flush=True)


if __name__ == "__main__":
    main()
