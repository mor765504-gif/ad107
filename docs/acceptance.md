# Acceptance protocol

1. Record stock hardware inventory, driver, PyTorch/CUDA versions and GPU status. No concurrent GPU workloads or benchmarks.
2. GEMM: use identical shape, seed, operand tensors, precision and software version for paired comparisons. Warm up and retain all seven timings. Report median and variability. Explicitly distinguish TF32 and FP32, and FP16 accumulation modes. If a requested mode is unavailable, mark unsupported, not passed.
3. Numeric check: compare sampled rows against FP64 multiplication using the same quantized inputs. Record maximum absolute error, relative L2 error and nonfinite count. This is a sampled correctness check, not a proof of equivalence for every workload.
4. Report temperature, power, clock and throttling, and any CUDA errors. Define tolerances from repeated stock measurements before judging changes; do not arbitrarily loosen them after seeing results. Preserve failures.
5. Keep raw results local by default. Performance, compatibility and stability conclusions require direct target evidence; distinguish community reports, mathematical estimates and experimental observations.
