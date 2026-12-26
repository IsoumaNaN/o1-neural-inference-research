# Efficient & Verifiable Neural Inference Research

Static open-science project portal for the non-commercial neural systems research program (Labs 1–7 and the unified `nckh_o1_engine` O(1) inference runtime).

**Project Page:** https://isoumanan.github.io/o1-neural-inference-research/

## Project Scope

- **Focus:** Non-commercial open-science ML systems research covering `O(1)` memory-bounded decoding, Tikhonov null-space continual learning & surgical unlearning, sequential reasoning verification, and bidirectional diffusion language models.
- **Verification:** Every module pairs an executable analytical theory verification script (`verify_theory.py`) with real open-weight GPU benchmarks (`1.5B–8B` on RTX 3060 12GB and A100-40GB/80GB).

## Summary of Research Modules

1. **`nckh_o1_engine`** — Unified Static `O(1)` StepAnchor-KV + CUDA Graph replay (`144.4 tok/s`, `5.86×` vs HF DynamicCache, `0.00e+00` bit-exact parity, `28.00 MB` constant KV VRAM through `T=4096`) + live FastAPI/SSE with `SafeNullMem-TTT`.
2. **Lab 1 (`NullMem-TTT+`)** — Replay-free Dual Soft-Tikhonov Null-Space continual memory consolidation (`66.7%–91.7%` EM, `83×–259×` lower KL drift, flat `3.14 GB` VRAM to `32K+`).
3. **Lab 2 (`DiffuCraft`)** — Bidirectional feature-drift caching (`3.34×–4.70×` speedup), `AnchorMask-Snap` (`100%` JSON schema in `7.6` NFEs), and `Antithetic-RLVR` (`+26.6 pts` GSM8K on LLaDA-8B).
4. **Lab 3 (`LatentGuard-LRM`)** — `InfoGain-SPRT-Halt` (`-35.1%` think tokens at `100%` retention), `HybridSpec-CoT`, and `NP-LPV` (`0.8258` AUROC step-error detection).
5. **Lab 4 (`dLLM-UnlearnGuard`)** — `AQN-MDU` quantization-resilient bidirectional unlearning (`0%` positive NF4 snap-back, `35.9×` post-NF4 Retain90 recovery on LLaDA-8B).
6. **Lab 5 (`SafeNullMem-TTT`)** — Triple Soft-Tikhonov null-space + `3σ` MAD spectral gate + `O(1)` Woodbury Surgical-Undo (`0.00%` ASR, `1.0000` AUROC across 4/4 scenarios, `510–1111 ms` undo).
7. **Lab 6 (`ThinkKV-Guard`)** — `StepAnchor-KV + InfoGain-SPRT` (`98.96%–100%` anchor retention, `4.00×` drop in premise-loss unfaithfulness, `19.77 MB` KV).
8. **Lab 7 (`DiffuPatch`)** — Traceback-guided localized bidirectional code repair (`86.11%` HumanEval matched, `100%` MBPP `syntax_name`, `12.04×` faster decode vs Qwen2.5-Coder-7B).
