# Optional OpenCV CUDA reference, from the project root in x64 Native Tools PowerShell.
$ErrorActionPreference="Stop"
$PSNativeCommandUseErrorActionPreference=$true
New-Item -ItemType Directory -Force build | Out-Null
if((Test-Path build/cvsrc) -or (Test-Path build/extra)){
    throw "Run this setup only once in a clean build tree."
}
git clone --depth 1 --branch 4.13.0 https://github.com/opencv/opencv.git build/cvsrc
git clone --depth 1 --branch 4.13.0 https://github.com/opencv/opencv_contrib.git build/extra
# Upstream CUDA 13.2 CCCL namespace compatibility fix.
$header="modules/cudev/include/opencv2/cudev/ptr2d/zip.hpp"
curl.exe -fsSL "https://raw.githubusercontent.com/opencv/opencv_contrib/08f346f8c1e5a867c19c558b9544a45067346442/$header" -o "build/extra/$header"
cmake -S build/cvsrc -B build/cvgpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DOPENCV_EXTRA_MODULES_PATH=$PWD/build/extra/modules" `
    "-DBUILD_LIST=cudev,core,imgproc,cudaarithm,cudafilters,cudaimgproc,cudafeatures2d,cudawarping,features2d,flann" `
    -DWITH_CUDA=ON -DCUDA_ARCH_BIN=8.9 -DCUDA_ARCH_PTX= -DWITH_CUDNN=OFF `
    -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DBUILD_TESTS=OFF `
    -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF `
    -DBUILD_JAVA=OFF -DBUILD_SHARED_LIBS=ON -DCPU_DISPATCH= -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build/cvgpu -j 8
