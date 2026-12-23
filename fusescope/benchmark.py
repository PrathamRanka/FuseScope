from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch
from torch.profiler import ProfilerActivity, profile

from .workload import make_inputs, residual_block_eager, theoretical_traffic_bytes

TensorFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - rank) + ordered[hi] * (rank - lo)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compile_function(fn: TensorFn) -> TensorFn:
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable. Install PyTorch 2.x or newer.")
    return torch.compile(fn, fullgraph=True, dynamic=False)


def measure_latency(
    fn: TensorFn,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    warmup: int,
    samples: int,
    iterations_per_sample: int,
) -> list[float]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn(*inputs)
        synchronize(device)

        results: list[float] = []
        if device.type == "cuda":
            for _ in range(samples):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iterations_per_sample):
                    fn(*inputs)
                end.record()
                end.synchronize()
                results.append(start.elapsed_time(end) / iterations_per_sample)
        else:
            for _ in range(samples):
                t0 = time.perf_counter()
                for _ in range(iterations_per_sample):
                    fn(*inputs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                results.append(elapsed_ms / iterations_per_sample)
    return results


def profile_call(
    fn: TensorFn,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    trace_path: Path | None = None,
) -> dict[str, object]:
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with torch.inference_mode():
        with profile(
            activities=activities,
            record_shapes=False,
            profile_memory=True,
            with_stack=False,
            acc_events=True,
        ) as prof:
            fn(*inputs)
            synchronize(device)

    events = prof.events()
    cuda_events = [e for e in events if "CUDA" in str(getattr(e, "device_type", "")).upper()]
    cpu_ops = [e for e in events if str(getattr(e, "name", "")).startswith("aten::")]

    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))

    return {
        "cuda_kernel_events": len(cuda_events) if device.type == "cuda" else None,
        "cuda_kernel_names": sorted({str(getattr(e, "name", "")) for e in cuda_events})[:12],
        "aten_operator_events": len(cpu_ops),
        "trace": str(trace_path) if trace_path else None,
    }


def parse_dtype(name: str) -> torch.dtype:
    mapping = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    return mapping[name]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fusescope",
        description="Find where PyTorch pointwise fusion pays off across tensor sizes.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument(
        "--sizes",
        default="4096,65536,262144,1048576,4194304",
        help="Comma-separated number of tensor elements.",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--iterations-per-sample", type=int, default=10)
    parser.add_argument("--skip-compile", action="store_true", help="Run eager baseline only.")
    parser.add_argument("--profile", action="store_true", help="Export Chrome traces for the largest size.")
    parser.add_argument("--out", default="results", help="Directory for CSV and JSON results.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested, but torch.cuda.is_available() is False.", file=sys.stderr)
        return 2
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    dtype = parse_dtype(args.dtype)
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    if not sizes or any(n <= 0 for n in sizes):
        print("--sizes must contain positive integers.", file=sys.stderr)
        return 2
    if min(args.warmup, args.samples, args.iterations_per_sample) < 1:
        print("warmup, samples and iterations-per-sample must be positive.", file=sys.stderr)
        return 2
    if device.type == "cpu" and dtype == torch.float16:
        print("CPU FP16 GELU support varies. Use --dtype fp32 or run on CUDA.", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    print(f"FuseScope | torch={torch.__version__} | device={device} | dtype={args.dtype}")
    print("This is a pointwise microbenchmark, not an LLM-serving benchmark.\n")

    for index, numel in enumerate(sizes):
        print(f"[{index + 1}/{len(sizes)}] {numel:,} elements...", flush=True)
        inputs = make_inputs(numel, device, dtype)
        eager = residual_block_eager
        eager_out = eager(*inputs)
        synchronize(device)
        eager_times = measure_latency(eager, inputs, device, args.warmup, args.samples, args.iterations_per_sample)
        eager_profile = profile_call(
            eager, inputs, device,
            out_dir / "traces" / f"eager_{numel}.json" if args.profile and index == len(sizes) - 1 else None,
        )

        compile_ms: float | None = None
        compiled_times: list[float] = []
        compiled_profile: dict[str, object] | None = None
        max_abs_error: float | None = None
        compile_error: str | None = None

        if not args.skip_compile:
            try:
                compiled = compile_function(eager)
                synchronize(device)
                compile_start = time.perf_counter()
                with torch.inference_mode():
                    compiled_out = compiled(*inputs)
                    synchronize(device)
                compile_ms = (time.perf_counter() - compile_start) * 1000.0
                max_abs_error = float((eager_out - compiled_out).abs().max().item())
                torch.testing.assert_close(compiled_out, eager_out, rtol=2e-3, atol=2e-3)
                compiled_times = measure_latency(
                    compiled, inputs, device, args.warmup, args.samples, args.iterations_per_sample
                )
                compiled_profile = profile_call(
                    compiled, inputs, device,
                    out_dir / "traces" / f"compiled_{numel}.json" if args.profile and index == len(sizes) - 1 else None,
                )
            except Exception as exc:  # keep the eager result useful if compiler support is missing
                compile_error = f"{type(exc).__name__}: {exc}"
                print(f"  compile skipped for this shape: {compile_error[:220]}")

        eager_median = statistics.median(eager_times)
        eager_p95 = percentile(eager_times, 0.95)
        compiled_median = statistics.median(compiled_times) if compiled_times else None
        compiled_p95 = percentile(compiled_times, 0.95) if compiled_times else None
        compile_overhead_estimate: float | None = None
        break_even: float | None = None
        if compile_ms is not None:
            # First compiled call includes compilation plus one execution.
            # Subtract one eager invocation as a rough estimate of compile overhead.
            compile_overhead_estimate = max(0.0, compile_ms - eager_median)
        if compile_overhead_estimate is not None and compiled_median is not None and eager_median > compiled_median:
            break_even = compile_overhead_estimate / (eager_median - compiled_median)

        eager_bytes, fused_bytes = theoretical_traffic_bytes(numel, inputs[0].element_size())
        row: dict[str, object] = {
            "device": str(device),
            "dtype": args.dtype,
            "numel": numel,
            "eager_median_ms": round(eager_median, 6),
            "eager_sample_p95_ms": round(eager_p95, 6),
            "compiled_median_ms": round(compiled_median, 6) if compiled_median is not None else None,
            "compiled_sample_p95_ms": round(compiled_p95, 6) if compiled_p95 is not None else None,
            "first_compiled_call_ms": round(compile_ms, 3) if compile_ms is not None else None,
            "compile_overhead_ms_estimate": round(compile_overhead_estimate, 3) if compile_overhead_estimate is not None else None,
            "compile_break_even_calls_estimate": round(break_even, 1) if break_even is not None else None,
            "eager_logical_bytes_estimate": eager_bytes,
            "ideal_fused_logical_bytes_estimate": fused_bytes,
            "eager_cuda_kernel_events": eager_profile["cuda_kernel_events"],
            "compiled_cuda_kernel_events": compiled_profile["cuda_kernel_events"] if compiled_profile else None,
            "max_abs_error": max_abs_error,
            "compile_error": compile_error,
        }
        rows.append(row)

        print(
            f"  eager median={eager_median:.4f} ms | p95={eager_p95:.4f} ms"
            + (f" | compiled median={compiled_median:.4f} ms | compile-first-call={compile_ms:.1f} ms" if compiled_median is not None and compile_ms is not None else "")
        )

    csv_path = out_dir / "fusescope_results.csv"
    json_path = out_dir / "fusescope_results.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU",
        "dtype": args.dtype,
        "warmup": args.warmup,
        "samples": args.samples,
        "iterations_per_sample": args.iterations_per_sample,
        "notes": [
            "CUDA timings use CUDA events; CPU timings use perf_counter.",
            "First compiled call includes compilation and initialization; it is reported separately.",
            "Memory traffic figures are logical estimates, not measured DRAM bytes.",
            "The break-even estimate assumes repeated requests of the same shape and excludes cache eviction or recompilation.",
        ],
        "results": rows,
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nWrote {csv_path} and {json_path}")
    if args.profile:
        print(f"Chrome traces (largest shape): {out_dir / 'traces'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
