RAMjet for llama.cpp
====================

A plugin that keeps BF16, F16 and FP32 models compressed in GPU memory while they run, about a third smaller for BF16
data. The weights are exactly the ones in your file. No conversion: any .gguf works as it is.

INSTALL
  1. Unpack the whole download:  tar xf RAMjet-llamacpp-linux-x64.tar.gz
  2. Run ./install.sh in the unpacked folder. It looks for llama.cpp on your computer, shows what it found and asks
     before it adds anything. Then it runs a tiny test model with and without the plugin, and takes the plugin out
     again if anything is wrong.

  For one folder only:  ./install.sh FOLDER

USE
  Add --device RAMjet when you start llama.cpp:

      llama-server -m your-model.gguf --device RAMjet

  -dev RAMjet is the short form. In programs that start llama.cpp for you, add the same to their extra arguments, or set
  the environment variable LLAMA_ARG_DEVICE to RAMjet. Without it, llama.cpp does not load the plugin and runs exactly
  as before.

  A line starting with "RAMjet:" tells what the plugin did with your model.

WHEN IT HELPS
  - BF16 models, and F16 or FP32 files made from BF16 ones (most of them): about a third smaller, usually faster.
  - F16 files with true F16 precision: about 14% smaller, but 5 to 15% slower if the model fits on the GPU anyway.
  - Quantized models (Q4_K_M, Q8_0 and so on): no change.
  - It helps most when a model does not fit on your GPU without it.

NEEDS
  - Linux, x86-64, with an NVIDIA GTX 16, RTX 20 or newer and NVIDIA's driver. Tested only on an RTX 4070 so far, with
    Ubuntu 24.04 and Fedora 45 inside Windows (WSL).
  - A CUDA build of llama.cpp that uses shared libraries. Tested with the official b13792. It needs two downloads,
    llama-...-ubuntu-cuda-... and cudart-llama-...-ubuntu-cuda-..., with the files of both in one folder.
    It also needs OpenSSL 3, which very new distributions such as Fedora 45 no longer come with.
  - One GPU. LoRA adapters are not supported.

REMOVE
  Run ./install.sh --remove, or delete libggml-metal-ramjet.so from the llama.cpp folder. That one file is all that was
  added. After updating llama.cpp to a new folder, run install.sh again.

LICENSE
  Free for personal and other noncommercial use and for small businesses. Larger companies need a paid license.
  LICENSE.txt has the terms (Big Time Public License 2.0.2), NOTICE.txt the address to write to.
