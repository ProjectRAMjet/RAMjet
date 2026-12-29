# Project RAMjet

RAMjet lets [llama.cpp](https://github.com/ggml-org/llama.cpp) run full-precision language models in about a third less
GPU memory, usually without slowing them down. The weights stay compressed on the GPU while the model runs, and they are
**exactly** the weights in your file: this is not quantization.

It is a plugin for NVIDIA GPUs, on Windows and Linux. It works on ordinary `.gguf` files without converting them, and it
changes none of llama.cpp's own files.

**This is an early version. So far it has been tested on one GPU, an RTX 4070 Laptop. The Linux version is new and has
only been tested inside Windows (WSL).** Reports from other GPUs and from PCs that run Linux directly are very welcome.

## Will it help me?

| Your model | GPU memory for the weights | Speed when the model fits either way |
|---|---|---|
| BF16, or F16 / FP32 made from BF16 (most language models) | about a third less than as plain BF16 | faster in most tests |
| F16 with true F16 precision | about 14% less | 5 to 15% slower |
| FP32 with true FP32 precision (rare) | about 16% less | about the same |
| Quantized: Q8_0, Q4_K_M and so on | almost no change | the same or slightly slower: leave RAMjet off |

It helps most when a model does not quite fit on your GPU without it. You don't need to know what your file holds:
RAMjet looks at the weights while loading and compresses only what gets smaller.

## Measured

RTX 4070 Laptop with 8 GB, Windows, llama.cpp b13043, one user, a context of 4,096 tokens:

| Model | | Without RAMjet | With RAMjet |
|---|---|---|---|
| Qwen3-4B, BF16 | speed, automatic settings | 13 to 15 tokens/s | **33 to 36 tokens/s** |
| Qwen3-4B, BF16 | speed, best settings found by hand | 23.5 tokens/s | same as above |
| Qwen3-4B, BF16 | layers on the GPU, automatic settings | 25 of 37 | **all 37** |
| Qwen3-4B, FP32 file | speed, automatic settings | 4.5 tokens/s | **36.4 tokens/s** |
| Granite 3.1 3B A800M, F16 file | speed | 84 tokens/s | **105 tokens/s** |
| Granite 3.1 3B A800M, F16 file | GPU memory | 6,145 MB | **4,841 MB** |
| LFM2.5 8B A1B, BF16 | speed, automatic settings | 25.8 tokens/s | **32.6 tokens/s** |

Granite and LFM2.5 are mixture-of-experts models. Granite fits on the GPU either way, LFM2.5 does not fit either way.

Where it does worse: true F16 precision ran at 134 instead of 157 tokens/s on Qwen3-0.6B, and long prompts on
mixture-of-experts models were read between 7% faster and 70% slower. All measurements:
[formats.log](llamacpp/formats.log) and [experts.log](llamacpp/experts.log).

## Install

You need an NVIDIA GTX 16, RTX 20 or newer, and a CUDA build of llama.cpp. Get RAMjet from the
[releases page](../../releases).

**Windows** (64-bit)

1. Download `RAMjet-llamacpp-win-x64.zip` and unpack it.
2. Double-click `install.cmd`.

**Linux** (x86-64)

1. Download `RAMjet-llamacpp-linux-x64.tar.gz` and unpack it: `tar xf RAMjet-llamacpp-linux-x64.tar.gz`
2. Run `./install.sh` in the unpacked folder.

Either one looks for llama.cpp on your computer, shows what it found, and asks before adding anything. Then it runs a
tiny test model with and without RAMjet, and takes RAMjet out again if the answers differ.

It adds one file next to the llama.cpp programs: `ggml-metal-ramjet.dll` on Windows, `libggml-metal-ramjet.so` on Linux.
`uninstall.cmd` or `./install.sh --remove` takes it out.

On Linux, RAMjet works with llama.cpp's official CUDA builds and with ones you compile yourself, unless you build with
`-DBUILD_SHARED_LIBS=OFF`. The official builds come as two downloads, `llama-...` and `cudart-llama-...`, whose files
belong in one folder. They also need OpenSSL 3, which very new distributions such as Fedora 45 no longer come with.

## Use

Add `--device RAMjet` when you start llama.cpp:

    llama-server -m your-model.gguf --device RAMjet

`-dev RAMjet` is the short form. In programs that start llama.cpp for you, add it to their extra arguments, or set the
environment variable `LLAMA_ARG_DEVICE` to `RAMjet`. Without it, llama.cpp runs exactly as before. A line starting with
`RAMjet:` tells what was done with your model.

The context, llama.cpp's memory of the conversation, needs GPU memory too. If your model only just misses fitting, a
smaller one can make it fit and run much faster, for example `-c 8192`.

## What does not work yet

- AMD and Intel GPUs, and more than one GPU.
- LoRA adapters. Run these, and models spread over several GPUs, without `--device RAMjet`.
- gpt-oss, DeepSeek-V3 and parts of Gemma 4: their expert matrices have shapes RAMjet leaves uncompressed.

## Are the answers the same?

The weights are: while loading, every compressed matrix is decoded again and compared bit for bit with the original.
The multiplications add up in a different order than llama.cpp's, which changes the last digits of the results. In our
tests ordinary models wrote the same text. Mixture-of-experts models sometimes write a different word, because rounding
can tip the choice of an expert. The difference was smaller than between llama.cpp's own two attention methods.

## How it works

A BF16 weight is one sign bit, seven mantissa bits and eight exponent bits. Sign and mantissa are close to random, but
the exponents of a trained model fall into a few common values and need less than 3 bits each. RAMjet codes them with
[rANS](https://arxiv.org/abs/1311.2540), and its CUDA kernels decode the weights in the middle of the multiplication, in
the GPU's registers. Reading less memory saves about as much time as the decoding costs, or more.

That is how text is written, token by token. Longer prompts are read in batches, and there it is faster to expand a
matrix once for the whole batch. RAMjet then uses one scratch space, which holds one matrix at a time.

[DFloat11](https://github.com/LeanModels/DFloat11) showed before us that BF16 models can run losslessly compressed on a
GPU, using Huffman codes. [RESEARCH.md](RESEARCH.md) has a comparison with it.

## What is in this repository

- [`llamacpp/`](llamacpp/README.md): the plugin, its installer, how to build them, and tests.
- [`RESEARCH.md`](RESEARCH.md): the research kit in PyTorch that RAMjet grew out of, with the format, the measurements
  and what did not work. It was written before the plugin existed.
- `codec.cu`: the decoder that both use. The other `.py` and `.log` files here belong to the research kit.
- `fp8.*`: a prototype for FP8 weights, not in the plugin yet.
- `original/`: the first version, kept for comparison.

## License

RAMjet is free for personal and other noncommercial use, and for small businesses. Larger companies need a paid license.
The source is open to read, but these terms make it "source available" rather than open source.

[LICENSE.md](LICENSE.md) has the terms, the Big Time Public License 2.0.2, and decides in case of doubt. To ask for a
paid license, write to projectramjet@proton.me. [NOTICE.txt](NOTICE.txt) also has llama.cpp's own license.

Copyright 2026 Reagan Seidel. RAMjet is an independent project, not part of llama.cpp.
