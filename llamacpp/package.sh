#!/bin/bash
# Puts the plugin, the installer and its test model into one file to download, with the license and notices.
#   bash package.sh          build/RAMjet-llamacpp-win-x64.zip from build/rans.dll (run build.sh first)
#   bash package.sh linux    build/RAMjet-llamacpp-linux-x64.tar.gz from build/librans.so (run build-linux.sh first)
# PYTHON=<python with gguf and numpy>
set -e; cd "$(dirname "$0")"; P=${PYTHON:-python}
if grep -q CONTACT-ADDRESS-MISSING ../NOTICE.txt; then echo "Nothing made: put the address for license requests into NOTICE.txt first (2 places)."; exit 1; fi
if [ "$1" = linux ]; then N=RAMjet-llamacpp-linux-x64; else N=RAMjet-llamacpp-win-x64; fi
mkdir -p "build/$N"; cp ../LICENSE.md "build/$N/LICENSE.txt"; cp ../NOTICE.txt "build/$N/"
"$P" installer/make_test_model.py "build/$N/test.gguf"
if [ "$1" = linux ]; then
  cp build/librans.so "build/$N/libggml-metal-ramjet.so"; cp installer/install.sh "build/$N/"; cp installer/README-linux.txt "build/$N/README.txt"
  sed -i 's/\r$//' "build/$N"/*.txt; rm -f "build/$N.tar.gz"
  # No names of the computer it was made on, and the same rights wherever it was made.
  "$P" - "$N" <<'PY'
import sys,tarfile
def plain(t):t.uid=t.gid=0;t.uname=t.gname='root';t.mode=0o755 if t.isdir() or t.name.endswith(('.sh','.so')) else 0o644;return t
with tarfile.open('build/%s.tar.gz'%sys.argv[1],'w:gz') as f:f.add('build/'+sys.argv[1],sys.argv[1],filter=plain)
PY
  ls -l "build/$N" "build/$N.tar.gz"
else
  cp build/rans.dll "build/$N/ggml-metal-ramjet.dll"; cp installer/{install.cmd,uninstall.cmd,install.ps1,README.txt} "build/$N/"; rm -f "build/$N.zip"
  "$P" -c "import shutil,sys;shutil.make_archive('build/'+sys.argv[1],'zip','build',sys.argv[1])" "$N"; ls -l "build/$N" "build/$N.zip"
fi
