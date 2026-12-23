#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bundle=dist/Hushward.vst3/Contents/x86_64-win
mkdir -p "$bundle" "$work/objects"

blood load .
blood build --emit-ir --cdylib hushward.plugin --target x86_64-pc-windows-msvc -o "$work/ir"

flags() { sed -n "s/^$1: //p" "$work/ir/MANIFEST.txt" | head -1 | sed 's/-fms-runtime-lib=dll//'; }
code_flags=$(flags cflags)
export code_flags work
(cd "$work/ir" && printf '%s\0' *.ll | xargs -0 -P "${JOBS:-8}" -I{} sh -c 'clang -c $code_flags "$1" -o "$work/objects/$1.obj"' _ {})
read -ra native_flags <<< "$(flags native-cflags)"
(cd "$work/ir" && clang -c "${native_flags[@]}" native/*/src/host.c -o "$work/objects/host.obj")

echo 'int _fltused = 0;' > "$work/float.c"
printf '%s\n' EXPORTS GetPluginFactory InitDll ExitDll blood_last_trap_msg blood_last_trap_code > "$work/hushward.def"
zig cc -target x86_64-windows-gnu -shared -s -o "$bundle/Hushward.vst3" \
    "$work/float.c" "$work"/objects/*.obj "$work/hushward.def" \
    -lapi-ms-win-core-synch-l1-2-0 -lbcrypt -lws2_32 -luser32 -lgdi32 -lkernel32
rm -f "$bundle"/*.lib "$bundle"/*.pdb
ls -l "$bundle/Hushward.vst3"
