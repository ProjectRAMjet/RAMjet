# rANS plugin for llama.cpp (prototype)

Keeps the BF16 matrices of a `.gguf` compressed in GPU memory and multiplies straight from them. No conversion and no
change to llama.cpp: it is one DLL that adds a device, `RANS0`, which wraps llama.cpp's own CUDA backend.

    set GGML_BACKEND_PATH=<this folder>\build\rans.dll
    llama-server -m model-BF16.gguf --device RANS0

Without `--device RANS0`, llama.cpp behaves as usual. Tensors in other formats go to the CUDA backend untouched.

- `rans.cpp`: the plugin. `rans.cu`: its kernels, appended to `../codec.cu`.
- `build.sh`: build it. `compare.py`: compare text, speed and memory with normal llama.cpp. `make_gguf.py`: BF16 `.gguf` from a Qwen3 folder.

Every matrix is compressed while loading, then decoded and compared with the original before it is used.
A DLL built for one version of llama.cpp's backend interface is refused by others. Built and tested with b13043 on Windows.

Not done yet: more than one GPU, LoRA adapters, F16 and FP8 weights, matrices whose rows do not split evenly (they stay
uncompressed), exact memory planning (it assumes 11 of 16 bits), speed of long prompts.
