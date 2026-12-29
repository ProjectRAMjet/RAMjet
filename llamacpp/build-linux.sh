#!/bin/bash
# Builds build/librans.so on Linux. Usage: bash build-linux.sh LLAMA_BIN LLAMA_HEADERS CUDA_INCLUDE
#   LLAMA_BIN      folder with libggml.so and libggml-base.so
#   LLAMA_HEADERS  ggml.h, ggml-alloc.h, ggml-backend.h, ggml-backend-impl.h and gguf.h (those of b13043 also fit b13792)
#   CUDA_INCLUDE   folder with cuda.h
# Needs g++. The kernels are the same on every system: build/ptx.h comes from kernels.py, which needs PyTorch, or can be
# copied from a build on Windows. Uses neither the C++ library nor recent parts of the C library, so that one build runs
# on many distributions.
set -e; cd "$(dirname "$0")"; mkdir -p build
[ -f build/ptx.h ] || "${PYTHON:-python3}" -W ignore kernels.py ../codec.cu rans.cu build/ptx.h
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
# The driver may not be where the linker looks (WSL, containers), so link to an empty library of the same name.
grep -oE '\bcu[A-Z][A-Za-z0-9]*\(' rans.cpp | tr -d '(' | sort -u > "$W/names"
{ echo '#include <cuda.h>'; while read -r f; do echo "NAME $f"; done < "$W/names"; } | g++ -E -P -x c++ "-I$3" - | sed -n 's/^NAME \(.*\)/extern "C" void \1(){}/p' > "$W/cuda.cpp"
g++ -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 -o "$W/libcuda.so" "$W/cuda.cpp"
g++ -std=c++17 -O2 -Wall -Wno-unused-function -Wno-misleading-indentation -fPIC -shared -nostdlib++ -static-libgcc \
  -fno-exceptions -fno-rtti -fno-threadsafe-statics -fvisibility=hidden -DGGML_SHARED -DGGML_BACKEND_SHARED -DGGML_BACKEND_DL \
  -U_GNU_SOURCE -D_DEFAULT_SOURCE \
  "-I$2" -Ibuild "-I$3" -o build/librans.so rans.cpp "-L$1" "-L$W" -lggml -lggml-base -lcuda -lm -Wl,-s -Wl,--no-undefined
ls -l build/librans.so
echo "Needs: $(readelf -d build/librans.so | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p' | tr '\n' ' ')and $(objdump -T build/librans.so | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1)"
