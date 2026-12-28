#!/bin/sh
set -eu
mkdir -p build
dub test --compiler=ldc2
dub build --compiler=ldc2
ldc2 -Isource tests/compute.d libkiriscope.a -L-lpng16 -L-ldl -of=build/check
build/check
if [ "$#" -gt 0 ]; then
  ./build-vulkan.sh "$1"
  build/check vulkan build/libkiri_vk.so
fi
