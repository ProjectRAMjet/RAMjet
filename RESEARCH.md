# Qwen3 BF16 rANS GPU decoder | review kit

Start with codec.cu (all device code), then fast.py (optional speedups outside the matrices), codec.py (GPU encoder, histogram normalization, median timing), model.py (full integration), driver.py (NVRTC and CUDA driver bindings), sequence.py (eager generation and teacher-forced comparison), store.py (compressed checkpoint, pack and load), generate.py (generation with an advancing cache, optional DFloat11 comparison), test_codec.py and test_model.py (correctness, PyTorch integration, damaged files). original/ holds the kit and logs before the seeded, word-packed format. Logs are from an RTX 4070 Laptop, Windows, Python 3.12, torch 2.9.0+cu128, transformers 4.57.6, numpy 2.5.5, safetensors 0.8.0. No model files included. No training or modification of the checkpoint.

## Reproduce from this folder in PowerShell
    $python = 'C:\AI\XYZ\venv\Scripts\python.exe'
    & $python codec.py
    & $python model.py
    & $python sequence.py
    & $python test_codec.py
    & $python store.py pack qwen3-0.6b.rans.safetensors
    & $python store.py check qwen3-0.6b.rans.safetensors
    & $python test_model.py qwen3-0.6b.rans.safetensors
    & $python generate.py qwen3-0.6b.rans.safetensors    # see its header for sustained and rested runs

Set the RANS_MODEL environment variable to use another local BF16 Qwen3 checkpoint with tied embeddings, in one or several safetensors files. Qwen3-0.6B and Qwen3-4B are tested. The default is root in codec.py, a Qwen/Qwen3-0.6B checkpoint (SHA256 F47F71177F32BCD101B7573EC9171E6A57F4F4D31148D38E382306F42996874B). The driver uses the Windows CUDA 12 NVRTC DLL included with this PyTorch wheel and compiles for the current GPU. No Visual Studio build required. No network access required. These are research scripts for known shapes, not a hardened file decompressor. store.load verifies SHA-256 checksums, structure, and every stream with bounds checks before use; checksums detect damage, not tampering. Inputs are checked for dtype, device and shape. An out-of-range token ID gives a row of NaN, because raising would need a GPU sync on every call. Kernels assume a single current CUDA device. driver.py opts its process out of Windows efficiency mode, which otherwise slows background Python several times over and ruins eager timings.

## Format
Each BF16 word is split into one literal byte (sign in bit 7, seven mantissa bits) and an 8-bit exponent. Each tensor has a 4096-entry 16 KiB decode LUT, plus one word for the exponent window in the L>0 format. Index with low 12 state bits. LUT packs symbol, slot minus CDF, and normalized frequency into 8/12/12 bits. Counts are normalized to 4096. Frequencies at most 4095. Encoder runs twice to size then compact the variable-length refill stream. All memory measurements include state, 32-bit offsets, LUTs and literals. No host offload during replay.

- L=0 microbenchmark: serial legacy format, 1024 literals, little-endian 32-bit state and byte refills, lower bound 2^23, one thread per block of weights. Equivalent layout to CPU design. No archive interchange test.
- L>0: one warp decodes 32 independent states and 32*L consecutive words. 16-bit refills and lower bound 2^15. L must be a multiple of 4 and at least 8. One rANS symbol covers two consecutive words of a lane, which halves the table lookups, multiplies and warp ballots per weight. Its 8-bit code holds two 4-bit exponents relative to a 16-value window chosen per matrix. Code 0 is an escape: both raw exponents follow as one 16-bit unit. Bit 31 of a warp's offset marks warps with escapes (about 20% here); only they run the escape check. The alphabet is chosen to trade size against escapes (ESCAPE in codec.py).
  Reverse encoder uses warp ballots to reserve slots in the same order as forward consumption. Offset is measured in 16-bit units. This differs from the legacy stream. Literals are stored four per 32-bit lane word, so a warp reads 128 contiguous bytes every four words. The last two literals of each lane are not stored: they seed the initial encoder state (32768 + 16 bits) and are recovered from the final decoder state. That returns 16/L bits per weight of the 32/L state cost, for roughly 1 bit of extra stream per lane.
- Fused: one warp per output row, L=width/32, BF16 reconstructed in registers, FP32 FMA and warp reduction, BF16 result written by the kernel. The launch arguments are prebuilt per matrix. Each weight is decoded once and applied to 1 to 8 input vectors, one compiled kernel per count; results do not depend on the grouping. Embedding lookup decodes just the requested rows of the same packed output matrix.
- Path choice in fused mode (Packed.linear, thresholds in codec.py): matrices over 16 MiB, here the output head, use fused up to 8 tokens and then tiles of about 4096 rows, so they never need a full scratch copy. Smaller matrices use fused up to 4 tokens, then a temporary full matrix. Tiles are split evenly and rounded to 32 rows, because PyTorch's own BF16 multiply is less accurate below roughly 1000 rows and for odd row counts. With 4128-row tiles the output head matched native bit for bit at 9, 16 and 128 tokens.
- Staged 32/64: L is the number of symbols per lane. The tied embedding/output uses 32 even in 64 mode. Temporary full matrix followed by PyTorch F.linear, released per layer. These modes stay bit-exact with native logits and still pay the full scratch cost, including the output head. Native model biases and normalization remain unchanged.
- File: store.py packs one tensor at a time and writes safetensors. store.load builds the model on the meta device and copies all tensors into one CUDA allocation, so the full model is never expanded and allocator slack is avoided. Metadata names the symbol split (CODEC), so another split can be added without misreading old files. Format 3 files load as they are. Files from the two formats before that (one exponent per symbol) are checked and converted on load.
- PyTorch: the Compressed module owns all compressed data in one registered buffer. state_dict, load_state_dict, .cpu(), .cuda() and deepcopy work; kernel arguments are rebuilt on the next use. Decoding requires CUDA, and weights get no gradients.

FP8 prototype: fp8.cu, fp8.py, fp8_model.py and fp8_accuracy.py code FP8 weights the same way, with one scale per row or per 128 x 128 block. Results in fp8.log. It is separate from store.py. fp8_model.py can take its layers from an official checkpoint such as Qwen3-4B-FP8 (fourth argument), but still needs a store.py file for the embedding and head. fp8_llamacpp.py times llama.cpp's FP8 kernel, called through its own DLLs, against both kernels here. The FP8 kernels expect finite inputs: infinity and NaN would turn into ordinary numbers. Set Plain.check = True to raise an error instead, which costs a wait for the GPU on every call.
## Interpret results
Speed against native depends on temperature, because decoding leans on the GPU core clock more than native inference does. This laptop throttles under load, from about 2400 to 1605 MHz. Short tests, including model.log, mix both states; prefer generate.log. It uses a static KV cache that advances for 64 steps inside one replayed CUDA graph. Sustained rows are timed after 25 s of load. GPU ms per step:

| context | native | rANS | DFloat11 | GPU state |
|---|---|---|---|---|
| 128 | 9.19 | 8.63 | 18.17 | sustained |
| 512 | 10.71 | 10.42 | 20.06 | sustained |
| 2048 | 17.62 | 17.19 | 28.67 | sustained |
| 4096 | 26.81 | 25.73 | 37.51 | sustained |
| 128 | 8.17 | 8.12 | 17.73 | rested |
| 2048 | 13.35 | 13.57 | 24.54 | rested |

rANS beat native in 9 of 9 sustained rounds at every context. Rested, the two are within 2%. Weights take 816 MB against 1192 MB. Step by step from Python, without a graph, launch overhead dominates and rANS is usually slightly slower than native.

Qwen3-4B (generate-4b.log): 8.04 GB packs to 5.41 GB, 10.762 bits per weight, every matrix verified. Native BF16 does not fit whole on this 8 GB GPU, so it is compared on the first 14 layers. Both models use fast.py, sustained load, GPU ms per step, rANS won 21 of 21 rounds:

| context | native, 14 layers | rANS, 14 layers |
|---|---|---|
| 128 | 15.47 | 12.24 |
| 2048 | 17.25 | 14.43 |
| 4096 | 18.84 | 16.41 |

All 36 layers, rANS only, GPU ms per step. Format 3 ran first and last because the laptop slows as it heats up:

| context | format 3 | format 4 | format 4 with fast.py | format 3 again |
|---|---|---|---|---|
| 128 | 30.69 | 28.60 | 27.49 | 32.35 |
| 2048 | 40.75 | 38.75 | 31.67 | 43.65 |
| 4096 | 51.91 | 49.62 | 35.82 | 54.43 |

Step by step from Python at 128 tokens, wall ms per token under sustained load: format 3 took 37.2 and 40.5 (first and last run), format 4 took 37.7, and format 4 with fast.py took 31.4. Stacking matrices alone does not speed up Python stepping; fast.py does.

Qwen3-0.6B in format 4 with fast.py on both sides, GPU ms per graph step, native / rANS: 6.89 / 6.14 at 128 tokens and 9.88 / 9.21 at 2048. Python stepping on 0.6B takes 20 to 40 ms under sustained load and varies too much between runs to rank anything.

Against offloading, measured with format 3, the complete model step by step from Python at 128 tokens: rANS 60.8 ms per token, native with four layers offloaded by accelerate 226.4 ms. Other offloading software may be faster than accelerate.

What changed in format 4: matrices that multiply the same input are stacked and decoded by one launch (Q/K/V, and the MLP gate/up), and rows longer than 2560 weights are shared by 2 or 4 warps. A 2560-row matrix is only 1.5 GPU-fulls of warps, so half the GPU used to idle at the end. Format 3 files still load, unchanged and slower; pack again to upgrade.

fast.py is optional and helps native too: one kernel per RMS normalization, and attention without the per-step copy of the KV cache, which is most of the gain at long contexts. Logits error against FP32 on 0.6B is the same with and without these changes, to within noise.

An earlier run in generate-4b.log shows 39.2 ms for all layers at 128 tokens, and the same command later gave 33.2 ms. The likely cause is memory throttling: from about 75 C this laptop lowers its memory clock from 8001 to 7001 or 6001 MHz, which costs up to a quarter of the bandwidth, even with the core clock locked. generate.py now logs both clocks. With the core locked at 1605 MHz, matrix work per 4B layer takes 0.643 ms with rANS against 0.825 native at 8001 MHz, and 0.796 against 1.098 at 6001 MHz (fp8.log). Compare only numbers taken in one alternating run.

Tried and dropped: 64-bit states with 32-bit refills (about 1% larger, no reliable gain once reads are cold), a decode table in shared memory (slower), reading literals ahead (no gain). On the big matrices the decoder already reads at 85 to 95% of the bandwidth native inference gets. Benchmarks that repeat one matrix are misleading here: compressed matrices partly fit the 32 MB L2 cache, while in a model every read is cold. That includes micro.log.

micro.log repeats individual operations, so cache effects matter. model.log measures full-model forward CUDA graph replay, batch one, fixed 127-token KV history plus one token, and separate prompt processing. Seven groups of 5 replays, median, after warmups. Fixed inputs and KV; no tokenizer or sampler. Memory is torch.cuda memory_allocated and max_memory_allocated in decimal MB, excluding allocator reserve, CUDA context etc. In model.py and sequence.py, conversion starts from the full native model on the GPU and peaks far higher; use store.py to avoid that. Compare both native controls to see clock variation. sequence.log runs 4 prompts x 64 cached greedy steps without graph replay, excluding prefill, forcing 64 steps even past EOS. Also compares predictions conditioned on matching native token prefixes. Real text benchmarks are limited. Decoder checks compare each unique BF16 matrix and all embedding rows. Fused reduction can change logits and generated tokens, despite exact weights. No llama.cpp integration or integer Q4/Q6 decoding.

## Independent review questions
1. Audit warp refill ordering and normalization for rare exponents. Are there unsafe edge cases?
2. Check CUDA graph capture, allocator lifetime, tying, and timing fairness. Does launch overhead hide the actual performance cost?
3. Can we narrow state overhead or fuse multi-token matmul without losing speed? Can we match native reduction order?
4. How should we compare with official DFloat11 given kernel, embedding and scratch-memory differences?

DFloat11 comparison: generate.py --dfloat11 DIR runs a checkpoint made by optional_df11.py with the official compressor. Same source weights, prompts, cache, stream and step function; its logits equal native. Two cautions. DFloat11 launches on CuPy's current stream, so a torch CUDA graph omits its decoding unless CuPy is given the capture stream, as generate.py does. Its published Qwen3 layout leaves the tied embedding uncompressed, which accounts for much of the size gap (939 MB against 816 MB): on the layer matrices alone it is slightly smaller, 10.907 bits per weight against 10.958. Official implementation: https://github.com/LeanModels/DFloat11
