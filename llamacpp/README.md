# rANS plugin for llama.cpp (prototype)

Keeps the BF16, F16 and FP32 matrices of a `.gguf` compressed in GPU memory and multiplies straight from them. No
conversion and no change to llama.cpp: it is one DLL that adds a device, `RANS0`, which wraps llama.cpp's own CUDA
backend.

    set GGML_BACKEND_PATH=<this folder>\build\rans.dll
    llama-server -m model-F16.gguf --device RANS0

Without `--device RANS0`, llama.cpp behaves as usual. Tensors in other formats go to the CUDA backend untouched.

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

Every matrix is compressed while loading, then decoded and compared with the original before it is used. One that would
shrink by less than 3% is kept as it is (`RANS_MIN_SAVING=<percent>` changes that).

llama.cpp plans memory before it hands over any weights. For F16 and FP32 the plugin looks into the file named on the
command line or in `LLAMA_ARG_MODEL`; if it finds none, it plans for the largest size.

Long prompts are read faster with `-ub 2048`, since each batch decodes the model once.

- `rans.cpp`: the plugin. `rans.cu`: its kernels, appended to `../codec.cu`.
- `build.sh`: build it. `compare.py`: compare text, speed and memory with normal llama.cpp.
- `make_gguf.py`: BF16 `.gguf` from a Qwen3 folder. `make_test.py`: files whose label and content differ, from that.

A DLL built for one version of llama.cpp's backend interface is refused by others. Built and tested with b13043 on
Windows, with Qwen3.

Not done yet: the expert matrices of mixture-of-experts models (llama.cpp multiplies them with another operation, so
they stay uncompressed), FP8 and 4-bit data inside BF16 files, FP8 files, more than one GPU, LoRA adapters, matrices
whose rows do not split evenly.
