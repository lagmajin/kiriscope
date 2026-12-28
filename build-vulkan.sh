#!/bin/sh
set -eu
mkdir -p build
case ${1:-glsl} in
  glsl) glslangValidator -V shaders/filter.comp -o build/filter.spv ;;
  hlsl) dxc -spirv -T cs_6_0 -E main -fvk-u-shift 1 0 shaders/filter.hlsl -Fo build/filter.spv ;;
  *) echo "usage: $0 [glsl|hlsl]" >&2; exit 1 ;;
esac
glslangValidator -D -D__spirv__=1 -V -S comp -e main shaders/video.hlsl -o build/video.spv
spirv-val build/video.spv
spirv-val build/filter.spv
# Embed exactly the validated words (little-endian Linux).
{
  echo 'static const uint shader[] = {'
  od -An -v -tu4 build/filter.spv | awk '{for (i=1;i<=NF;i++) print $i ","}'
  echo '};'
} > build/vk.h
{
  echo 'static const uint videoShader[] = {'
  od -An -v -tu4 build/video.spv | awk '{for (i=1;i<=NF;i++) print $i ","}'
  echo '};'
} > build/vkvideo.h
${CXX:-c++} -std=c++17 -O2 -fPIC -shared -Ibuild native/vulkan.cpp -lvulkan -o build/libkiri_vk.so
