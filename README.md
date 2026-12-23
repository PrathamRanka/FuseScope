# FuseScope

**When does `torch.compile`'s pointwise fusion actually pay for itself?**

FuseScope is a small PyTorch experiment that compares an eager pointwise inference-style block with the same function compiled by `torch.compile`. It sweeps tensor sizes and reports steady-state latency, first compiled-call time, a compile break-even estimate, profiler event counts, and logical memory-traffic estimates. The reported sample P95 is the 95th percentile of short batch-average timing samples, not an end-user request-latency P95.

It is intended as a reproducible learning tool for kernel fusion and benchmarking—not as an LLM serving benchmark or a substitute for Nsight profiling.

## The workload

```python
import torch.nn.functional as F

def residual_block(x, residual, bias):
    y = x + residual
    y = y + bias
    return F.gelu(y, approximate="tanh")
```

The eager path dispatches the pointwise operations separately. On supported backends, `torch.compile` may fuse compatible pointwise operations. FuseScope checks numerical equivalence and profiles each path rather than assuming fusion occurred.

## Why the break-even calculation matters

Compilation has an upfront cost. The first compiled call includes compilation plus one execution, so FuseScope subtracts one eager median invocation as a rough compile-overhead estimate. If the compiled path saves `eager_ms - compiled_ms` per invocation, the simple amortization estimate is:

```text
compile_overhead_estimate = first_compiled_call_ms - eager_median_ms
break_even_calls = compile_overhead_estimate / (eager_ms - compiled_ms)
```

This is only an estimate for repeated calls with the same shape. It does not model cache eviction, dynamic-shape recompilation, server cold starts, or concurrent traffic.

## Install

Use Python 3.10+ and PyTorch 2.2+.

Install the PyTorch build appropriate for your machine from the official selector: https://pytorch.org/get-started/locally/

Then:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / WSL: source .venv/bin/activate
pip install -e .
```

For NVIDIA GPU benchmarking, a CUDA-enabled PyTorch install and a working NVIDIA driver are required. WSL2/Linux is generally the smoother environment for CUDA compiler tooling; `torch.compile` support depends on the installed PyTorch/backend combination.

## Run

Automatic device selection:

```bash
python -m fusescope --device auto
```

Explicit CUDA run:

```bash
python -m fusescope --device cuda --dtype fp32 --sizes 4096,65536,262144,1048576,4194304 --warmup 30 --samples 30 --iterations-per-sample 20 --profile
```

CPU smoke test:

```bash
python -m fusescope --device cpu --sizes 4096,65536 --warmup 5 --samples 8 --iterations-per-sample 5
```

If the compiler backend is unavailable, get the eager baseline first:

```bash
python -m fusescope --device auto --skip-compile
```

## Outputs

The `results/` directory contains:

- `fusescope_results.csv` — one row per tensor size.
- `fusescope_results.json` — results plus environment and benchmark configuration.
- `traces/*.json` — optional Chrome traces for the largest tensor size. Open them in Perfetto (`https://ui.perfetto.dev/`) or Chrome tracing tools.

On CUDA, latency is measured with CUDA events. On CPU, it uses `perf_counter`. The first compiled call is reported separately from warmed steady-state calls. CUDA kernel-event counts come from `torch.profiler`; they are not inferred from the number of Python operations.

## Reading the results

Look for the tensor size where:

1. compiled steady-state latency becomes lower than eager latency;
2. the profiler shows fewer CUDA kernel events;
3. the first-call compilation cost can be amortized over the expected number of requests.

A fused path is not automatically faster for every shape or deployment. Small tensors, compilation overhead, backend support, shape variability, and launch overhead can change the result.

## Measurement notes

The logical memory-traffic estimate uses a simplified model for FP32/FP16/BF16 tensors:

- Eager: two additions plus GELU, estimated as 8 element transfers (read/write counts) per element.
- Ideal fused path: three input reads plus one output write, estimated as 4 element transfers per element.

These are logical traffic estimates, not hardware-counter measurements of DRAM traffic. Cache hits, compiler decisions, vectorization, alignment, and actual generated kernels affect physical traffic.

Do not compare CPU results with GPU results as if they were the same benchmark. Record the GPU model, PyTorch version, CUDA version, dtype, tensor sizes, warmup, and iteration counts when sharing results.

## Validation performed

The project tests and a small CPU smoke run were executed with PyTorch 2.10.0+cpu. No CUDA device was available in the build environment, so CUDA profiling and RTX 3050 performance numbers have not been claimed or validated here. Run the CUDA command above on your own GPU before publishing hardware results.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Scope

FuseScope currently explores one simple pointwise block. It does not implement custom CUDA/Triton kernels, benchmark a full transformer, or prove end-to-end LLM serving improvements. The next step would be to add more workloads (normalization, residual, activation) and compare profiler traces on multiple GPU architectures.

## References

- PyTorch `torch.compile`: https://pytorch.org/docs/stable/generated/torch.compile.html
- PyTorch Profiler: https://pytorch.org/docs/stable/profiler.html
- Inference Engineering, Chapter 4, sections on CUDA kernel selection, kernel fusion, and profiling.
