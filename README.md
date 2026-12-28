# Qwen3 BF16 rANS GPU decoder | review kit

Start with codec.cu (all device code), then codec.py (GPU encoder, histogram normalization, median timing), model.py (full integration), driver.py (NVRTC and CUDA driver bindings), sequence.py (eager generation and teacher-forced comparison), store.py (compressed checkpoint, pack and load), test_codec.py (round trips on awkward inputs). original/ holds the kit and logs before the seeded, word-packed format. Logs are from an RTX 4070 Laptop, Windows, Python 3.12, torch 2.9.0+cu128, transformers 4.57.6, numpy 2.5.5, safetensors 0.8.0. No model files included. No training or modification of the checkpoint.

## Reproduce from this folder in PowerShell
    $python = 'C:\AI\XYZ\venv\Scripts\python.exe'
    & $python codec.py
    & $python model.py
    & $python sequence.py
    & $python test_codec.py
    & $python store.py pack qwen3-0.6b.rans.safetensors
    & $python store.py check qwen3-0.6b.rans.safetensors

Change root in codec.py for a different local Qwen/Qwen3-0.6B checkpoint (one model.safetensors, SHA256 F47F71177F32BCD101B7573EC9171E6A57F4F4D31148D38E382306F42996874B). The driver uses the Windows CUDA 12 NVRTC DLL included with this PyTorch wheel and compiles for the current GPU. No Visual Studio build required. No network access required. These are research scripts for known shapes and trusted inputs, not a hardened file decompressor. store.load checks the format tag, sizes and offsets, but a damaged or malicious stream can still make kernels read out of bounds. Do not pass untrusted compressed buffers, invalid token IDs, noncontiguous output buffers or unsupported dimensions. Kernels assume a single current CUDA device.

## Format
Each BF16 word is split into one literal byte (sign in bit 7, seven mantissa bits) and an 8-bit exponent. Each tensor has a 4096-entry 16 KiB decode LUT. Index with low 12 state bits. LUT packs symbol, slot minus CDF, and normalized frequency into 8/12/12 bits. Counts are normalized to 4096. Frequencies at most 4095. Encoder runs twice to size then compact the variable-length refill stream. All memory measurements include state, 32-bit offsets, LUTs and literals. No host offload during replay.

- L=0 microbenchmark: serial legacy format, 1024 literals, little-endian 32-bit state and byte refills, lower bound 2^23, one thread per block of weights. Equivalent layout to CPU design. No archive interchange test.
- L>0: one warp decodes 32 independent states and 32*L consecutive words. 16-bit refills and lower bound 2^15. L must be a multiple of 4 and at least 8. Reverse encoder uses warp ballots to reserve slots in the same order as forward consumption. Offset is measured in 16-bit units. This differs from the legacy stream. Literals are stored four per 32-bit lane word, so a warp reads 128 contiguous bytes every four steps. The last two literals of each lane are not stored: they seed the initial encoder state (32768 + 16 bits) and are recovered from the final decoder state. That returns 16/L bits per weight of the 32/L state cost, for roughly 1 bit of extra stream per lane.
- Fused: one warp per output row, L=width/32, BF16 reconstructed in registers, FP32 FMA and warp reduction, BF16 result written by the kernel. The launch arguments are prebuilt per matrix. One-token input only. Embedding lookup decodes just the requested rows of the same packed output matrix. Multi-token linear calls stage a temporary BF16 matrix per operation.
- Staged 32/64: L is the number of symbols per lane. The tied embedding/output uses 32 even in 64 mode. Temporary full matrix followed by PyTorch F.linear, released per layer. Native model biases and normalization remain unchanged.
- File: store.py packs one tensor at a time and writes safetensors. store.load builds the model on the meta device and copies all tensors into one CUDA allocation, so the full model is never expanded and allocator slack is avoided.

## Interpret results
micro.log repeats individual operations, so cache effects matter. model.log measures full-model forward CUDA graph replay, batch one, fixed 127-token KV history plus one token, and separate prompt processing. Seven groups of 5 replays, median, after warmups. Fixed inputs and KV; no tokenizer or sampler. Memory is torch.cuda memory_allocated and max_memory_allocated in decimal MB, excluding allocator reserve, CUDA context etc. In model.py and sequence.py, conversion starts from the full native model on the GPU and peaks far higher; use store.py to avoid that. Compare both native controls to see clock variation. sequence.log runs 4 prompts x 64 cached greedy steps without graph replay, excluding prefill, forcing 64 steps even past EOS. Also compares predictions conditioned on matching native token prefixes. Real text benchmarks are limited. Decoder checks compare each unique BF16 matrix and all embedding rows. Fused reduction can change logits and generated tokens, despite exact weights. No llama.cpp integration or integer Q4/Q6 decoding.

## Independent review questions
1. Audit warp refill ordering and normalization for rare exponents. Are there unsafe edge cases?
2. Check CUDA graph capture, allocator lifetime, tying, and timing fairness. Does launch overhead hide the actual performance cost?
3. Can we narrow state overhead or fuse multi-token matmul without losing speed? Can we match native reduction order?
4. How should we compare with official DFloat11 given kernel, embedding and scratch-memory differences?

DFloat11 was not installed or benchmarked. optional_df11.py is an untested adapter for the official dfloat11 Python package with a separately compressed matching checkpoint as its argument. Verify the checkpoint identity, GPU residency and graph support first. If graph capture is unsupported, compare only matching eager runs. Official implementation: https://github.com/LeanModels/DFloat11
