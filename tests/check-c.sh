#!/bin/sh
set -eu
./build-c.sh
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
cc -std=c11 -Iinclude tests/capi.c -Lbuild -lkiriscope -o build/check-c
c++ -std=c++17 -Iinclude tests/capi.c -Lbuild -lkiriscope -o build/check-cpp
build/check-c "$@"
build/check-cpp "$@"
