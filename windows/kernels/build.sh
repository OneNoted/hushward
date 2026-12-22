#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${NVCC:-nvcc}" -ptx -arch=compute_75 -O3 -ftz=true -fmad=true -prec-div=false -prec-sqrt=false -o model.tmp model.cu
sed 's/^\.version .*/.version 7.0/; /^\/\//d; /^$/d' model.tmp > model.ptx
rm model.tmp
