#!/bin/bash
# Puts build/rans.dll, the installer and its test model into build/RAMjet-llamacpp-win-x64.zip. Run build.sh first.
# Usage: PYTHON=<python with gguf and numpy> bash package.sh
set -e; cd "$(dirname "$0")"; N=RAMjet-llamacpp-win-x64; mkdir -p "build/$N"
cp build/rans.dll "build/$N/ggml-metal-ramjet.dll"; cp installer/{install.cmd,uninstall.cmd,install.ps1,README.txt} "build/$N/"
"${PYTHON:-python}" installer/make_test_model.py "build/$N/test.gguf"
"${PYTHON:-python}" -c "import shutil,sys;shutil.make_archive('build/'+sys.argv[1],'zip','build',sys.argv[1])" "$N"; ls -l "build/$N" "build/$N.zip"
