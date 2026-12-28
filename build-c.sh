#!/bin/sh
set -eu
mkdir -p build
ldc2 -shared -relocation-model=pic -link-defaultlib-shared -O2 -Isource bindings/capi.d \
  source/kiriscope/package.d source/kiriscope/tracking.d source/kiriscope/compute.d -L-lpng16 -L-ldl -of=build/libkiriscope.so
