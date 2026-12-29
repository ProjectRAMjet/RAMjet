# RAMjet: rANS-compressed weights in llama.cpp (prototype)

Keeps the BF16, F16 and FP32 matrices of a `.gguf` compressed in GPU memory and multiplies straight from them. No
conversion and no change to llama.cpp: it is one library that adds a device, `RAMjet`, which wraps llama.cpp's own CUDA
backend.

    llama-server -m model-F16.gguf --device RAMjet      (or -dev RAMjet, for short)

Without `--device RAMjet`, llama.cpp does not even load it. Tensors in other formats go to the CUDA backend untouched. One
line starting with `RAMjet:` tells what was done with the model, also when there was nothing to gain.

## Installing

`build.sh`, then `package.sh`, make `build/RAMjet-llamacpp-win-x64.zip`. Whoever unpacks it and double-clicks
`install.cmd` gets RAMjet added to the llama.cpp folders on their computer, after being asked. `uninstall.cmd` takes it
out. On Linux, `build-linux.sh` and `package.sh linux` make `build/RAMjet-llamacpp-linux-x64.tar.gz`, with `./install.sh`
and `./install.sh --remove`.

- **One file is added, nothing is changed.** llama.cpp loads backends by file name, so the library is installed as
  `ggml-metal-ramjet.dll` or `libggml-metal-ramjet.so`: Metal only exists on Macs, which leaves that name free elsewhere.
  It tells llama.cpp to skip it unless `RAMjet` is on the command line or in `LLAMA_ARG_DEVICE`.
- **Every install is tested.** A tiny expert model with random weights must give the same tokens with and without the
  plugin. If not, the plugin is taken out again, or the version from before is put back.
- **Other llama.cpp versions:** while loading, the plugin compares the internal structures it uses with what llama.cpp's
  own functions say, and declines if they differ.

A bare `--RAMjet` is not possible for a plugin: llama.cpp refuses options it does not know, mostly before it loads any
plugin.

For development, `GGML_BACKEND_PATH=<this folder>\build\rans.dll` (on Linux `build/librans.so`) loads the plugin without
installing it.

## What decides the size is the content, not the label

Many files store weights in a wider format than they were made in. While loading, the plugin finds out how many mantissa
bits each matrix really uses and stores only those:

| The matrix holds | Bits per weight | Usual speed when the model fits either way |
|---|---|---|
| BF16 data, stored as BF16, F16 or FP32 | about 10.8 | faster, most of all for FP32 files |
| F16 precision, stored as F16 or FP32 | about 13.8 | F16: 5 to 15% slower. FP32: faster |
| true FP32 | about 26.8 | about the same |

`contents.py` shows what a file holds, also for files on Hugging Face without downloading them. `formats.log` has what
was found in popular files, and measurements.

## Mixture-of-experts models

Expert matrices are kept compressed too. Writing text decodes only the experts each token uses, and was 20 to 25% faster
for realistic shapes where the whole model fits either way. Long prompts were 7% faster to 70% slower at the default
batch size, depending on the model. When some experts stay on the CPU, they set most of the pace, but more of the
model fits on the GPU: LFM2.5 wrote 26% faster with 0.1.2.

Rounding in a different order can tip the choice of an expert, so a text may differ from normal llama.cpp's now and
then. The difference is smaller than between llama.cpp's own two attention methods. `experts.log` has the measurements.

## Good to know

Every matrix is compressed while loading, then decoded and compared with the original before it is used. One that would
shrink by less than 3% is kept as it is (`RAMJET_MIN_SAVING=<percent>` changes that).

llama.cpp plans memory before it hands over any weights. So the plugin looks into the file named on the command line or
in `LLAMA_ARG_MODEL`, and runs the encoder's tables over small samples of up to 32 matrices. That came out 0 to 2% above
the real size for eight test files. If it finds no file, it plans with 11 bits per weight for BF16, 14 for F16 and 27
for FP32. The context and working memory are ordinary CUDA buffers, but come from a buffer type of the plugin's own
device, `RAMjet_plain`: llama.cpp adds memory up by device, and up to 0.1.1 it left them out of its plan.

Long prompts are read faster with `-ub 2048`, since each batch decodes the model once.

- `rans.cpp`: the plugin. `rans.cu`: its kernels, appended to `../codec.cu`.
- `build.sh`: build it on Windows. `build-linux.sh`: build it on Linux; `build/ptx.h` can come from either.
- `package.sh`: make the file to download from it and `installer/`.
- `compare.py`: compare text, speed and memory with normal llama.cpp.
- `test_experts.py`: check the expert kernels against PyTorch.
- `make_gguf.py`: BF16 `.gguf` from a Qwen3 folder. From that, `make_test.py` makes files whose label and content differ,
  and `make_moe.py` mixture-of-experts files.

Built against b13043. Tested on Windows with the CUDA 13.5 builds b13043, b13095 and b13792 (29 December 2026) and the
CUDA 12.4 build b13792, with Qwen3, Granite 3.1 and LFM2.5, all on one RTX 4070 Laptop. Other GPUs from Turing (GTX 16,
RTX 20) on should work but are untested.

On Linux, tested with the official CUDA 13.5 build b13792 on Ubuntu 24.04 and Fedora 45, and on Ubuntu with b13792
compiled with its usual settings (reusing the CUDA library of the official build), in its build folder, installed, and
with its backends in a folder of their own as distributions package it. All inside Windows (WSL 2); not tested on Linux
without Windows. One library serves all of these; it needs glibc 2.29 or newer. A llama.cpp built as one piece
(`-DBUILD_SHARED_LIBS=OFF`) cannot load plugins. Fedora 45 has no OpenSSL 3, which the official build needs to start,
with or without the plugin.

Not done yet: FP8 and 4-bit data inside BF16 files, FP8 files, more than one GPU, LoRA adapters, matrices whose
rows do not split evenly (all experts of gpt-oss, some of Gemma 4), expert stacks of more than 2^31 weights
(DeepSeek-V3). Such matrices stay uncompressed, and models that need more than one GPU or LoRA should be run without the
plugin.

## License

Big Time Public License 2.0.2 (`../LICENSE.md`): free for noncommercial use and small businesses, paid for larger
companies. `../NOTICE.txt` has the address for requests and llama.cpp's own license.
