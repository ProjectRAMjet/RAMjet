#!/usr/bin/env bash
# Adds the RAMjet plugin to llama.cpp folders, or takes it out again.
#   ./install.sh                find llama.cpp on this computer, show what was found, ask, then install and test
#   ./install.sh ~/llama.cpp    only this folder, or several one after the other
#   ./install.sh --remove       take the plugin out
#   --yes                       do not ask
# It adds one file, libggml-metal-ramjet.so, next to the llama.cpp programs and changes nothing else. llama.cpp loads
# backends by file name; "metal" only exists on Macs, so on Linux the name is free.
set -u; export LC_ALL=C
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
name=libggml-metal-ramjet.so; programs='llama-server llama-cli llama'
remove=; yes=; folders=(); server=; busy=; copy=; work=$(mktemp -d) || exit 1; chmod 755 "$work"
unset GGML_BACKEND_PATH LLAMA_ARG_DEVICE

# With sudo, only writing files needs the extra rights: run llama.cpp as the user who called it.
user=()
if [ "$(id -u)" = 0 ] && [ -n "${SUDO_UID:-}" ] && command -v setpriv > /dev/null; then
    user=(setpriv "--reuid=$SUDO_UID" "--regid=$SUDO_GID" --init-groups)
fi

has() { compgen -G "$(printf '%q' "$1")/$2" > /dev/null; }
program() { local p; for p in $programs; do [ -f "$1/$p" ] && [ -x "$1/$p" ] && { echo "$1/$p"; return; }; done; return 1; }

# Prints the folders with llama.cpp programs, on the PATH and on the drives of this computer, not on those of others.
find_llama() {
    local p at type
    {
        for p in $programs; do type -ap "$p"; done
        { echo /; while read -r _ at type _; do case $type in ext[234]|btrfs|xfs|zfs|f2fs|bcachefs|ntfs*|fuseblk|exfat) printf '%b\n' "$at";; esac; done < /proc/mounts; } | sort -u |
            while IFS= read -r at; do
                find "$at" -xdev \( -path /proc -o -path /sys -o -path /tmp -o -path /var/lib/docker -o -path /var/lib/containers -o -name .snapshots -o -name '.Trash*' -o -path '*/share/Trash' \) -prune \
                    -o -type f \( -name llama-server -o -name llama-cli \) -perm -u+x -print 2> /dev/null
            done
    } | while IFS= read -r p; do p=$(dirname "$(readlink -f "$p")"); printf '%s %s\n' "$(stat -c %d:%i "$p")" "$p"; done | sort -u -k1,1 | cut -d' ' -f2- | sort
}

# Prints the libraries that this file needs and the system does not find.
missing() { "${user[@]}" ldd "$1" 2> /dev/null | sed -n 's/^[[:space:]]*\(.*\) => not found.*/\1/p' | sort -u | tr '\n' ' '; }
explain() {
    case $1 in
        *libcuda.so*) echo 'the NVIDIA driver is missing (libcuda.so.1)'; return;;
        *libllama*|*libggml*|*libmtmd*) set -- "$1" 'They belong to llama.cpp itself: the system does not look in the folder they were installed in.';;
        *libcudart*|*libcublas*) set -- "$1" 'llama.cpp offers them as a separate download, cudart-llama-....tar.gz. Put them into this folder.';;
        *libssl.so.3*) set -- "$1" 'They belong to OpenSSL 3. Your distribution may offer it as a package next to its newer version.';;
    esac
    echo "llama.cpp cannot run on the GPU here, because these files are missing: $1"; [ $# -lt 2 ] || echo "      $2"
}

# Prints why the plugin cannot work in this folder, or nothing if it can.
obstacle() {
    local p base cuda gone
    p=$(program "$1") || { echo 'there is no llama.cpp program in it'; return; }
    gone=$(missing "$p"); [ -z "$gone" ] || { explain "$gone"; return; }
    if has "$1" 'libggml-base.so*'; then base=$1
    else base=$("${user[@]}" ldd "$p" 2> /dev/null | sed -n 's/.*libggml-base\.so.* => \(\/.*\) (.*/\1/p' | head -1); base=${base:+$(dirname "$base")}; fi
    [ -n "$base" ] || { echo 'this llama.cpp was built as one piece and cannot load plugins'; return; }
    cuda=$(find -L "$1" "$base" -maxdepth 1 -name 'libggml-cuda*.so*' 2> /dev/null | head -1)
    [ -n "$cuda" ] || cuda=$(find -L "$base" -maxdepth 3 -name 'libggml-cuda*.so*' 2> /dev/null | head -1)
    [ -n "$cuda" ] || { echo 'this is not a CUDA build of llama.cpp'; return; }
    # By the time llama.cpp loads this one, its own libraries are there, wherever they lie.
    gone=$(missing "$cuda" | tr ' ' '\n' | grep -v '^libggml' | tr '\n' ' '); [ -z "${gone// /}" ] || explain "$gone"
}

# Sends one request to the test server and prints the answer: ask PATH [JSON]
ask() (
    exec 3<> "/dev/tcp/127.0.0.1/$port" || exit 1
    if [ $# -gt 1 ]; then printf 'POST %s HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "$1" ${#2} "$2" >&3
    else printf 'GET %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n' "$1" >&3; fi
    timeout 60 cat <&3
) 2> /dev/null

stop_server() { [ -z "$server" ] || { kill -9 "$server"; wait "$server"; server=; } 2> /dev/null; }

# Runs the test model in this folder's llama-server on one device. Sets tokens to the generated ones, said to what the
# plugin said, and failure to what went wrong.
run_test() {
    local dir=$1 device=$2 log=$work/log end n i prompt answer why
    tokens=; said=; failure=
    while port=$((20000 + RANDOM % 20000)); (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; do :; done
    (cd "$work" && exec "${user[@]}" "$dir/llama-server" -m "$here/test.gguf" --device "$device" --host 127.0.0.1 --port "$port" -c 1024 -np 1) > "$log" 2>&1 < /dev/null &
    server=$!; end=$((SECONDS + 90))
    until ask /health | grep -q '"ok"'; do
        if ! kill -0 "$server" 2> /dev/null; then wait "$server" 2> /dev/null; failure="llama-server stopped with code $?"; server=; break; fi
        if [ $SECONDS -gt $end ]; then failure='llama-server did not get ready in 90 seconds'; break; fi
        sleep .2
    done
    # Short and long prompts use different kernels, and only repeated work is recorded, so ask everything twice.
    for n in 8 200 8 200; do
        [ -z "$failure" ] || break
        prompt=; for ((i = 0; i < n; i++)); do prompt+=,$((3 + (i * i * 7 + n) % 250)); done
        answer=$(ask /completion "{\"prompt\":[${prompt:1}],\"n_predict\":32,\"temperature\":0,\"cache_prompt\":false,\"ignore_eos\":true,\"return_tokens\":true}" | grep -oE '"tokens": *\[[0-9, ]*\]' | head -1 | grep -oE '[0-9]+')
        i=$(wc -w <<< "$answer")
        if [ "$i" = 32 ]; then tokens+=$(echo $answer)'|'; else failure="llama-server returned $i tokens instead of 32"; fi
    done
    stop_server
    said=$(grep -ao 'RAMjet:.*' "$log")
    if [ -n "$failure" ]; then
        why=$(sort -u <<< "$said"); [ -n "$why" ] || why=$(grep -aiE 'error|invalid|fail|abort' "$log" | head -3)
        [[ $why != *'invalid device'* ]] || why='llama.cpp could not load the plugin'
        [ -z "$why" ] || failure+=$'\n'$(sed 's/^/      /' <<< "$why")
    fi
}

# Takes the new plugin out and puts the version from before back, if there was one.
undo() {
    busy=
    if ! rm -f "$1.new" "$1"; then echo "  It could not be taken out again. Close llama.cpp and delete $1"
    elif [ -e "$1.old" ]; then mv -f "$1.old" "$1" && echo '  The version that was there before is back in place.'
    else echo '  RAMjet was taken out again.'; fi
}

fail() { echo "  Failed: $1"; }

install_plugin() {
    local dir=$1 target=$1/$name before list
    if [ -x "$dir/llama-server" ]; then
        run_test "$dir" CUDA0 2> /dev/null; before=$tokens # without what bash says when a program crashes
        [ -z "$failure" ] || { fail "llama.cpp does not work here even without RAMjet: $failure"; echo '  Nothing was changed.'; return 1; }
    fi
    copy=$target.new
    if ! { cp "$here/$name" "$target.new" && chmod 755 "$target.new"; } 2> "$work/why"; then
        rm -f "$target.new" 2> /dev/null; fail 'could not write to the folder. If it belongs to the system, put sudo in front of the command.'
        echo "      ($(head -1 "$work/why"))"; echo '  Nothing was changed.'; return 1
    fi
    # Moving is safe while llama.cpp is running: it keeps the file it has open.
    busy=$target; [ ! -e "$target" ] || mv -f "$target" "$target.old"
    mv -f "$target.new" "$target"; copy=
    if [ -x "$dir/llama-server" ]; then
        run_test "$dir" RAMjet 2> /dev/null
        if [ -z "$failure" ]; then
            if [[ $said != *'compressed and checked'* ]]; then failure='llama.cpp ran, but the plugin did not compress anything'
            elif [ "$tokens" != "$before" ]; then failure='the test model answered differently with and without the plugin'; fi
        fi
    else
        list=$(cd "$work" && "${user[@]}" timeout 60 "$(program "$dir")" --list-devices 2>&1 < /dev/null); failure=
        [[ $list == *RAMjet:* ]] || failure="llama.cpp did not load it. It said:"$'\n'$list
    fi
    if [ -n "$failure" ]; then fail "$failure"; undo "$target"; return 1; fi
    busy=; rm -f "$target.old"
    if [ -x "$dir/llama-server" ]; then echo '  Works: the test model gives the same answers with and without it.'
    else echo '  Installed, and llama.cpp loads it. The test with a model needs llama-server, which is not in this folder, so it was skipped.'; fi
}

remove_plugin() {
    if rm -f "$1/$name" "$1/$name.old" "$1/$name.new" 2> "$work/why"; then echo '  Removed.'
    else fail "could not delete it. If the folder belongs to the system, put sudo in front of the command."; echo "      ($(head -1 "$work/why"))"; return 1; fi
}

confirm() { local a; [ -z "$yes" ] || return 0; read -r -p $'\n'"$1 [Y/n] " a || return 1; [[ $a =~ ^[[:space:]]*([Yy]|[Yy][Ee][Ss])?[[:space:]]*$ ]]; }

trap 'stop_server; rm -rf "$work"' EXIT
trap 'echo; echo "  Stopped."; stop_server; [ -z "$copy" ] || rm -f "$copy"; [ -z "$busy" ] || undo "$busy"; exit 130' INT TERM HUP

for a; do
    case $a in
        --remove) remove=1;; --yes|-y) yes=1;;
        --help|-h) sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 0;;
        -*) echo "Unknown option $a. Try --help."; exit 1;;
        *) [ -e "$a" ] || { echo "There is no folder $a"; exit 1; }
           [ -d "$a" ] || a=$(dirname "$a"); folders+=("$(readlink -f "$a")");;
    esac
done
if [ -z "$remove" ]; then
    [ "$(uname -m)" = x86_64 ] || { echo "This plugin is for x86-64 computers, not for $(uname -m)."; exit 1; }
    for f in "$name" test.gguf; do [ -f "$here/$f" ] || { echo "Missing: $here/$f. Unpack the whole download first, then run install.sh from there."; exit 1; }; done
fi

found=()
if [ ${#folders[@]} -gt 0 ]; then
    for f in "${folders[@]}"; do
        # The programs may lie deeper, for example in build/bin when llama.cpp was compiled here.
        if ! program "$f" > /dev/null; then
            deeper=(); while IFS= read -r p; do deeper+=("$(dirname "$p")"); done < <(find "$f" -maxdepth 4 -type f -name llama-server -perm -u+x 2> /dev/null | sort)
            [ ${#deeper[@]} -eq 0 ] || { found+=("${deeper[@]}"); continue; }
        fi
        # Links to programs lead to where llama.cpp looks for plugins.
        p=$(program "$f") && f=$(dirname "$(readlink -f "$p")"); found+=("$f")
    done
else
    echo 'Looking for llama.cpp on your drives. This can take a minute.'
    while IFS= read -r f; do found+=("$f"); done < <(find_llama)
fi

usable=(); others=
for f in ${found[@]+"${found[@]}"}; do
    if [ -n "$remove" ]; then [ ! -e "$f/$name" ] || usable+=("$f")
    else why=$(obstacle "$f"); if [ -n "$why" ]; then others+="  $f"$'\n'"      $why"$'\n'; else usable+=("$f"); fi; fi
done
[ -z "$others" ] || printf '\nNot possible here:\n%s' "$others"
if [ ${#usable[@]} -eq 0 ]; then
    if [ -n "$remove" ]; then echo 'RAMjet is not installed in any llama.cpp folder found.'; exit 0; fi
    printf '\nNo llama.cpp was found that can use RAMjet. It needs a CUDA build, for example llama-...-bin-ubuntu-cuda-13.5-x64.tar.gz\nand its cudart-... file from https://github.com/ggml-org/llama.cpp/releases, which also run on other distributions, or one\nyou compiled yourself. If you have one, name its folder: ./install.sh FOLDER\n'
    exit 1
fi
if [ -n "$remove" ]; then verb=Remove; printf '\nRAMjet is installed in:\n'; else verb=Add; printf '\nRAMjet can be added to:\n'; fi
printf '  %s\n' "${usable[@]}"
all=; [ ${#usable[@]} -eq 1 ] || all=" in all ${#usable[@]} folders"
confirm "$verb it$all?" || { echo 'Nothing was changed. To choose a folder yourself, name it: ./install.sh FOLDER'; exit 0; }

failed=0
for f in "${usable[@]}"; do
    printf '\n%s\n' "$f"
    if [ -n "$remove" ]; then remove_plugin "$f" || failed=$((failed + 1))
    else echo '  Installing and testing...'; install_plugin "$f" || failed=$((failed + 1)); fi
done
if [ -z "$remove" ] && [ $failed -lt ${#usable[@]} ]; then
    printf '\nTo use it, add --device RAMjet when you start llama.cpp:\n  llama-server -m your-model.gguf --device RAMjet\nWithout that, llama.cpp runs exactly as before. It helps with BF16, F16 and FP32 models; quantized ones run as usual.\n'
fi
[ $failed -eq 0 ]
