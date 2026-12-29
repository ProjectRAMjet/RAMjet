#!/bin/bash
# Puts build/rans.dll, the installer and its test model into build/RAMjet-llamacpp-win-x64.zip, with the license and
# notices. Run build.sh first.
# Usage: PYTHON=<python with gguf and numpy> bash package.sh
set -e; cd "$(dirname "$0")"; N=RAMjet-llamacpp-win-x64; mkdir -p "build/$N"
cp build/rans.dll "build/$N/ggml-metal-ramjet.dll"; cp installer/{install.cmd,uninstall.cmd,install.ps1,README.txt} "build/$N/"
cp ../LICENSE.md "build/$N/LICENSE.txt"; cp ../NOTICE.txt "build/$N/"
"${PYTHON:-python}" installer/make_test_model.py "build/$N/test.gguf"
rm -f "build/$N.zip"
if grep -q CONTACT-ADDRESS-MISSING ../NOTICE.txt; then echo "No zip made: put the address for license requests into NOTICE.txt first (2 places)."; exit 1; fi
"${PYTHON:-python}" -c "import shutil,sys;shutil.make_archive('build/'+sys.argv[1],'zip','build',sys.argv[1])" "$N"; ls -l "build/$N" "build/$N.zip"
