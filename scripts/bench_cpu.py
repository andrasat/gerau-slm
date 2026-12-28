"""Step 2 CPU throughput pilot benchmark (plan 1.5 / Step 2, L0 empirical).

Runs the committed Step 2 protocol for the three internal variants
(``dense_small``, ``dense_large``, ``routed_learned``) in fp32 and int8:
  * batch 1, greedy decode, static KV cache;
  * prompt lengths {64, 128, 256}, decode 100 tokens, warmup 5, runs 20;
  * thread counts {4, 6, 12};
  * quantization parity smoke check on deterministic integer (x, y) batches;
  * the native C-core microbenchmark (``native/build/bench_kernels``).

Timings are L0 empirical and machine labeled.  Running with the default
``--machine-label dev-only`` records dev-machine numbers, which NEVER satisfy
the mandatory Ryzen 5 3600 target-PC gate and must not be reported as target
numbers.  Only an explicit ``--machine-label ryzen-target`` run of the full
committed protocol on an x86_64 Linux host records the gate as run; any other
use of that label is rejected by the argument parser.

Run from the repo root:

    .venv/bin/python scripts/bench_cpu.py --machine-label dev-only \
        --output artifacts/step2_bench/dev_mac_pilot.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform as platform_mod
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from slm.bench import (
    DECODE_TOKENS,
    MEASURED_RUNS,
    PROMPT_LENGTHS,
    THREAD_COUNTS,
    WARMUP_RUNS,
    benchmark_model_decode,
)
from slm.config import ModelConfig, dense_large, dense_small, routed
from slm.model import TransformerLM
from slm.quant import (
    check_quantization_parity,
    quantize_dense_dynamic_int8,
    quantize_routed_int8,
)

CANONICAL_CONTEXT_LENGTH = 256
PARITY_SEED = 20261227
PARITY_BATCH_SHAPES: tuple[tuple[int, int], ...] = ((2, 32), (1, 48))
MODEL_SEED = 0
C_CORE_THREADS = "1,4,6,12"

VARIANT_NAMES: tuple[str, ...] = ("dense_small", "dense_large", "routed_learned")
PRECISION_NAMES: tuple[str, ...] = ("fp32", "int8")


def _variant_config(name: str) -> ModelConfig:
    if name == "dense_small":
        return dense_small()
    if name == "dense_large":
        return dense_large()
    if name == "routed_learned":
        return routed("learned")
    raise ValueError(f"unknown variant {name!r}")


def _quantize(model: TransformerLM, variant: str) -> TransformerLM:
    if variant == "routed_learned":
        return quantize_routed_int8(model)
    return quantize_dense_dynamic_int8(model)


def _canonical_kv_bytes(cfg: ModelConfig) -> int:
    """KV-cache bytes for the canonical context_length=256 config (KVCache)."""
    canonical = replace(cfg, context_length=CANONICAL_CONTEXT_LENGTH)
    # Two fp32 caches (K, V): layers * batch(1) * heads * context * head_dim * 4.
    return 2 * canonical.n_layers * canonical.n_heads * canonical.context_length * canonical.head_dim * 4


def _build_model(cfg: ModelConfig, variant: str, precision: str) -> TransformerLM:
    torch.manual_seed(MODEL_SEED)
    model = TransformerLM(cfg).eval()
    if precision == "fp32":
        return model
    if precision == "int8":
        return _quantize(model, variant).eval()
    raise ValueError(f"unknown precision {precision!r}")


def _make_parity_batches(cfg: ModelConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(PARITY_SEED)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch_size, seq_len in PARITY_BATCH_SHAPES:
        x = torch.randint(
            0, cfg.vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long
        )
        y = torch.randint(
            0, cfg.vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long
        )
        batches.append((x, y))
    return batches


def _run_quantization_parity(variants: list[str]) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for variant in variants:
        cfg = replace(_variant_config(variant), context_length=CANONICAL_CONTEXT_LENGTH)
        t0 = time.perf_counter()
        fp32_model = _build_model(cfg, variant, "fp32")
        q_model = _quantize(fp32_model, variant).eval()
        batches = _make_parity_batches(cfg)
        parity = check_quantization_parity(fp32_model, q_model, batches)
        parity["batch_shapes"] = [list(shape) for shape in PARITY_BATCH_SHAPES]
        parity["seed"] = PARITY_SEED
        parity["elapsed_sec"] = time.perf_counter() - t0
        results[variant] = parity
    return results


def _parse_csv_ints(raw: str, name: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(p == "" for p in parts):
        raise ValueError(f"--{name} must be a comma-separated list of ints, got {raw!r}")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(
                f"--{name} values must be ints, got {part!r} in {raw!r}"
            ) from exc
        if value < 1:
            raise ValueError(f"--{name} values must be >= 1, got {value}")
        if value not in values:
            values.append(value)
    return values


def _parse_csv_choices(
    raw: str, name: str, allowed: tuple[str, ...]
) -> list[str]:
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(p == "" for p in parts):
        raise ValueError(
            f"--{name} must be a comma-separated subset of {allowed}, got {raw!r}"
        )
    values: list[str] = []
    for part in parts:
        if part not in allowed:
            raise ValueError(
                f"--{name} value {part!r} not in {allowed} (from {raw!r})"
            )
        if part not in values:
            values.append(part)
    return values


def _ensure_c_bench_binary(root: Path) -> tuple[Path, bool]:
    binary = root / "native" / "build" / "bench_kernels"
    sources = (
        root / "native" / "platforms" / "cli" / "bench_kernels.c",
        root / "native" / "core" / "slm_kernels.c",
        root / "native" / "core" / "slm_kernels.h",
        root / "native" / "Makefile",
    )
    needs_build = not binary.exists()
    if not needs_build:
        binary_mtime = binary.stat().st_mtime
        needs_build = any(
            src.exists() and src.stat().st_mtime > binary_mtime for src in sources
        )
    built = False
    if needs_build:
        print("[bench] building native C bench (make -C native bench)...", file=sys.stderr)
        proc = subprocess.run(
            ["make", "-C", str(root / "native"), "bench"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            details = []
            if proc.stdout.strip():
                details.append(f"stdout:\n{proc.stdout.strip()}")
            if proc.stderr.strip():
                details.append(f"stderr:\n{proc.stderr.strip()}")
            output = "\n".join(details) if details else "(no output captured)"
            raise RuntimeError(
                f"native C bench build failed (make -C native bench, "
                f"exit {proc.returncode}):\n{output}"
            )
        built = True
    return binary, built


def _run_c_bench(root: Path, warmup: int, runs: int) -> dict[str, Any]:
    binary, built = _ensure_c_bench_binary(root)
    command = [
        str(binary.relative_to(root)),
        "--threads",
        C_CORE_THREADS,
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--json",
    ]
    print("[bench] running " + " ".join(command), file=sys.stderr)
    t0 = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"C bench failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    parsed = json.loads(proc.stdout)
    return {
        "built_if_needed": built,
        "command": command,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "result": parsed,
    }


def _run_pytorch_benchmarks(
    variants: list[str],
    precisions: list[str],
    prompts: list[int],
    threads_list: list[int],
    decode_tokens: int,
    warmup: int,
    runs: int,
) -> tuple[list[dict[str, Any]], int]:
    extended_context = max(CANONICAL_CONTEXT_LENGTH, max(prompts) + decode_tokens)
    records: list[dict[str, Any]] = []
    for variant in variants:
        base_cfg = _variant_config(variant)
        canonical_kv = _canonical_kv_bytes(base_cfg)
        cfg = replace(base_cfg, context_length=extended_context)
        for precision in precisions:
            t_build = time.perf_counter()
            model = _build_model(cfg, variant, precision)
            build_sec = time.perf_counter() - t_build
            for prompt_len in prompts:
                for threads in threads_list:
                    t0 = time.perf_counter()
                    report = benchmark_model_decode(
                        model,
                        prompt_len=prompt_len,
                        decode_tokens=decode_tokens,
                        warmup_runs=warmup,
                        measured_runs=runs,
                        threads=threads,
                    )
                    elapsed = time.perf_counter() - t0
                    record = {
                        "variant": variant,
                        "precision": precision,
                        "model_context_length": extended_context,
                        "canonical_context_length": CANONICAL_CONTEXT_LENGTH,
                        "canonical_kv_bytes": canonical_kv,
                        "build_sec": build_sec,
                        "elapsed_sec": elapsed,
                        **report,
                    }
                    records.append(record)
                    print(
                        "[bench] "
                        f"{variant}/{precision} prompt={prompt_len} threads={threads} "
                        f"median_tok_s={report['decode']['median_tok_s']:.2f} "
                        f"ttft_ms={report['ttft']['median_sec'] * 1000:.2f} "
                        f"elapsed={elapsed:.2f}s",
                        file=sys.stderr,
                        flush=True,
                    )
    return records, extended_context


def _print_table(
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
    align: tuple[str, ...],
) -> None:
    all_rows = [headers, *rows]
    widths = [
        max(len(row[i]) for row in all_rows) for i in range(len(headers))
    ]

    def fmt(row: tuple[str, ...]) -> str:
        cells = []
        for i, cell in enumerate(row):
            if align[i] == "r":
                cells.append(cell.rjust(widths[i]))
            else:
                cells.append(cell.ljust(widths[i]))
        return "  ".join(cells)

    separator = "  ".join("-" * w for w in widths)
    print(fmt(headers))
    print(separator)
    for row in rows:
        print(fmt(row))


def _print_summary(report: dict[str, Any]) -> None:
    label = report["machine_label"]
    gate_ran = report["ryzen_target_gate_ran"]
    env = report["environment"]
    print("=== Step 2 CPU throughput pilot ===")
    print(f"machine_label: {label}")
    print(
        "environment: "
        f"platform={env['platform']} machine={env['machine']} "
        f"python={env['python_version']} torch={env['torch_version']} "
        f"cpu_count={env['cpu_count']}"
    )
    print(f"ryzen_target_gate_run: {gate_ran}")
    if gate_ran:
        print(
            "NOTE: machine_label='ryzen-target'; the Step 2 Ryzen target-PC gate "
            "is recorded as run by this labeled run."
        )
    else:
        print(
            "NOTE: The mandatory Step 2 Ryzen 5 3600 target-PC gate has NOT been "
            f"run (machine_label={label!r}). These timings are dev-only and must "
            "not be reported as target numbers or used to set Step 7 run caps."
        )
    print()

    print("Quantization parity (deterministic integer batches; canonical context 256):")
    parity = report["quantization_parity"]
    if parity:
        rows = []
        for variant in report["protocol"]["variants"]:
            p = parity[variant]
            rows.append(
                (
                    variant,
                    f"{p['rel_loss_delta']:.6f}",
                    f"{p['argmax_agreement']:.6f}",
                    f"{p['fp32_loss']:.6f}",
                    f"{p['int8_loss']:.6f}",
                )
            )
        _print_table(
            (
                "variant",
                "rel_loss_delta",
                "argmax_agreement",
                "fp32_loss",
                "int8_loss",
            ),
            rows,
            ("l", "r", "r", "r", "r"),
        )
    else:
        print("  (none)")
    print()

    print(
        "PyTorch decode throughput (batch 1, greedy, static KV cache; "
        f"model context_length={report['protocol']['extended_context_length']}, "
        f"canonical kv_bytes at context_length={CANONICAL_CONTEXT_LENGTH}):"
    )
    records = report["pytorch_benchmarks"]
    if records:
        rows = []
        for r in records:
            rows.append(
                (
                    r["variant"],
                    r["precision"],
                    str(r["prompt_len"]),
                    str(r["threads"]),
                    f"{r['decode']['median_tok_s']:.2f}",
                    f"{r['decode']['p95_tok_s']:.2f}",
                    f"{r['ttft']['median_sec'] * 1000.0:.2f}",
                    f"{r['ttft']['p95_sec'] * 1000.0:.2f}",
                    f"{r['weight_bytes']:,}",
                    f"{r['kv_bytes']:,}",
                    f"{r['canonical_kv_bytes']:,}",
                    f"{r['rss_bytes']:,}",
                )
            )
        _print_table(
            (
                "variant",
                "prec",
                "prompt",
                "threads",
                "median_tok_s",
                "p95_tok_s",
                "ttft_median_ms",
                "ttft_p95_ms",
                "weight_bytes",
                "kv_bytes",
                "canonical_kv_bytes",
                "rss_bytes",
            ),
            rows,
            ("l", "l", "r", "r", "r", "r", "r", "r", "r", "r", "r", "r"),
        )
    else:
        print("  (none)")
    print()

    c_bench = report["c_core_microbench"]
    if c_bench.get("skipped"):
        print("C-core microbenchmarks: skipped (--skip-c-bench)")
    else:
        print(
            "C-core microbenchmarks (native/build/bench_kernels; "
            f"warmup={report['protocol']['warmup']} "
            f"runs={report['protocol']['runs']}, threads sweep {C_CORE_THREADS}):"
        )
        results = c_bench["result"]["results"]
        rows = []
        for item in results:
            pos = item.get("pos")
            rows.append(
                (
                    str(item["threads"]),
                    item["name"],
                    str(pos) if pos is not None else "-",
                    f"{item['median_us']:.3f}",
                    f"{item['p95_us']:.3f}",
                    f"{item['gmac_per_sec']:.4f}",
                )
            )
        _print_table(
            ("threads", "kernel", "pos", "median_us", "p95_us", "gmac_per_sec"),
            rows,
            ("r", "l", "r", "r", "r", "r"),
        )
    print()

    print(f"Report JSON: {report['output_path']}")
    print(f"Total script runtime: {report['total_elapsed_sec']:.2f} s")


def _is_x86_linux() -> bool:
    return (
        platform_mod.system() == "Linux"
        and platform_mod.machine().lower() in ("x86_64", "amd64")
    )


def _is_full_protocol(args: argparse.Namespace) -> bool:
    return (
        args.threads == [4, 6, 12]
        and args.prompts == [64, 128, 256]
        and args.decode_tokens == 100
        and args.warmup >= 5
        and args.runs >= 20
        and args.variants == ["dense_small", "dense_large", "routed_learned"]
        and args.precisions == ["fp32", "int8"]
        and not args.skip_c_bench
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2 CPU throughput pilot benchmark (plan 1.5)."
    )
    parser.add_argument(
        "--machine-label",
        default="dev-only",
        help="machine provenance label: 'dev-only' (default) or 'ryzen-target'",
    )
    parser.add_argument(
        "--threads",
        default=",".join(str(t) for t in THREAD_COUNTS),
        help="comma-separated torch thread counts (default: 4,6,12)",
    )
    parser.add_argument(
        "--prompts",
        default=",".join(str(p) for p in PROMPT_LENGTHS),
        help="comma-separated prompt lengths (default: 64,128,256)",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=DECODE_TOKENS,
        help="decode tokens per run (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=WARMUP_RUNS,
        help="warmup runs (default: 5)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=MEASURED_RUNS,
        help="measured runs (default: 20)",
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANT_NAMES),
        help="comma-separated subset of dense_small,dense_large,routed_learned",
    )
    parser.add_argument(
        "--precisions",
        default=",".join(PRECISION_NAMES),
        help="comma-separated subset of fp32,int8",
    )
    parser.add_argument(
        "--skip-c-bench",
        action="store_true",
        help="skip the native C-core microbenchmark",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/step2_bench/pilot_report.json"),
        help="output report JSON path",
    )
    args = parser.parse_args(argv)

    if not args.machine_label.strip():
        parser.error("--machine-label must be non-empty")
    if args.decode_tokens < 1:
        parser.error("--decode-tokens must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    try:
        args.threads = _parse_csv_ints(args.threads, "threads")
        args.prompts = _parse_csv_ints(args.prompts, "prompts")
        args.variants = _parse_csv_choices(args.variants, "variants", VARIANT_NAMES)
        args.precisions = _parse_csv_choices(
            args.precisions, "precisions", PRECISION_NAMES
        )
    except ValueError as exc:
        parser.error(str(exc))

    is_x86_linux = _is_x86_linux()
    is_full_protocol = _is_full_protocol(args)
    if args.machine_label == "ryzen-target" and (
        not is_x86_linux or not is_full_protocol
    ):
        reasons = []
        if not is_x86_linux:
            reasons.append(
                "host is not x86_64 Linux "
                f"(platform={platform_mod.system()!r}, "
                f"machine={platform_mod.machine()!r})"
            )
        if not is_full_protocol:
            reasons.append(
                "run does not match the full committed protocol "
                "(threads=4,6,12; prompts=64,128,256; decode_tokens=100; "
                "warmup>=5; runs>=20; variants=dense_small,dense_large,routed_learned; "
                "precisions=fp32,int8; C-core bench enabled)"
            )
        parser.error(
            "--machine-label ryzen-target requires the full committed protocol "
            "on an x86_64 Linux target: " + "; ".join(reasons)
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    script_start = time.perf_counter()
    root = Path(__file__).resolve().parent.parent

    if args.machine_label != "ryzen-target":
        print(
            "NOTE: machine_label is "
            f"{args.machine_label!r}; timings are recorded as dev-only and do not "
            "satisfy the Step 2 Ryzen target-PC gate.",
            file=sys.stderr,
        )

    parity = _run_quantization_parity(args.variants)

    records, extended_context = _run_pytorch_benchmarks(
        variants=args.variants,
        precisions=args.precisions,
        prompts=args.prompts,
        threads_list=args.threads,
        decode_tokens=args.decode_tokens,
        warmup=args.warmup,
        runs=args.runs,
    )

    if args.skip_c_bench:
        c_bench: dict[str, Any] = {"skipped": True}
    else:
        c_bench = _run_c_bench(root, args.warmup, args.runs)

    gate_ran = (
        args.machine_label == "ryzen-target"
        and _is_x86_linux()
        and _is_full_protocol(args)
    )
    report: dict[str, Any] = {
        "report_version": 1,
        "machine_label": args.machine_label,
        "ryzen_target_gate_ran": gate_ran,
        "ryzen_target_gate_note": (
            "Step 2 Ryzen 5 3600 target-PC gate recorded as run by this labeled run."
            if gate_ran
            else "Step 2 Ryzen 5 3600 target-PC gate has NOT been run; "
            "these numbers are dev-only."
        ),
        "environment": {
            "platform": sys.platform,
            "platform_system": platform_mod.system(),
            "platform_release": platform_mod.release(),
            "machine": platform_mod.machine(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cpu_count": os.cpu_count(),
            "torch_default_num_threads": torch.get_num_threads(),
        },
        "protocol": {
            "variants": args.variants,
            "precisions": args.precisions,
            "prompts": args.prompts,
            "decode_tokens": args.decode_tokens,
            "warmup": args.warmup,
            "runs": args.runs,
            "threads": args.threads,
            "canonical_context_length": CANONICAL_CONTEXT_LENGTH,
            "extended_context_length": extended_context,
            "model_seed": MODEL_SEED,
            "parity_seed": PARITY_SEED,
            "parity_batch_shapes": [list(s) for s in PARITY_BATCH_SHAPES],
            "c_core_threads": C_CORE_THREADS,
        },
        "quantization_parity": parity,
        "pytorch_benchmarks": records,
        "c_core_microbench": c_bench,
        "total_elapsed_sec": time.perf_counter() - script_start,
        "output_path": str(args.output),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
