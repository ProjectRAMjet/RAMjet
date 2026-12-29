#!/bin/bash
# Builds build/rans.dll. Usage: PYTHON=<python with torch> bash build.sh LLAMA_BIN LLAMA_HEADERS
#   LLAMA_BIN      folder with ggml.dll and ggml-base.dll
#   LLAMA_HEADERS  ggml.h, ggml-alloc.h, ggml-backend.h, ggml-backend-impl.h and gguf.h of the same llama.cpp version
# Needs Visual Studio's C++ compiler and the CUDA toolkit, but no Windows SDK: shim/ stands in for the few headers
# used, and import libraries are made from the DLLs.
set -e; BIN=$(cygpath -m "$1"); SRC=$(cygpath -m "$2"); cd "$(dirname "$0")"; mkdir -p build
V=$(ls -d "/c/Program Files/Microsoft Visual Studio/"*/*/VC/Tools/MSVC/* | tail -1); C=$(ls -d "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/"* | tail -1)
V=$(cygpath -m "$V"); C=$(cygpath -m "$C"); B="$V/bin/Hostx64/x64"
"${PYTHON:-python}" -W ignore kernels.py ../codec.cu rans.cu build/ptx.h
export MSYS_NO_PATHCONV=1
def(){ name=$1; shift; printf '%s\n' "LIBRARY $name.dll" EXPORTS "$@" > build/$name.def; "$B/lib.exe" -nologo -machine:x64 -def:build/$name.def -out:build/$name.lib > /dev/null; }
def ucrtbase malloc free getenv atoi log log1p rint strcmp strncmp strlen fread fclose _fseeki64
def vcruntime140 memcpy memset
def kernel32 InitOnceExecuteOnce GetProcAddress LoadLibraryExA GetCommandLineW Sleep WideCharToMultiByte
for d in ggml ggml-base; do def $d $("$B/dumpbin.exe" -nologo -exports "$BIN/$d.dll" | awk '$1 ~ /^[0-9]+$/ && $4!="" {print $4}'); done
"$B/cl.exe" -nologo -c -O2 -W3 -std:c++17 -EHs-c- -GR- -GS- -Gs1000000 -Zc:threadSafeInit- -Zl -DGGML_SHARED -DGGML_BACKEND_SHARED -Ishim "-I$SRC" -Ibuild "-I$V/include" "-I$C/include" -Fobuild/rans.obj rans.cpp
"$B/link.exe" -nologo -dll -noentry -nodefaultlib -out:build/rans.dll build/rans.obj build/ggml.lib build/ggml-base.lib build/ucrtbase.lib build/vcruntime140.lib build/kernel32.lib "$C/lib/x64/cuda.lib"
