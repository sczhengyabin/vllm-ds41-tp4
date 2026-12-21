#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1
[[ $name =~ ^marl[0-9]+$ ]] || exit 1
mkdir -p ".build/$name"
image=${TP4_IMAGE:?Run make from tp4-n}
docker run --rm --network none --pull never -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES='' \
    -e HOME=/tmp -u "$(id -u):$(id -g)" -v "$PWD/src/$name:/src:ro" -v "$PWD/.build/$name:/out" \
    --entrypoint bash "$image" -c '
set -euo pipefail
cp -r /src /tmp/code
cd /tmp/code
dir=quantization/marlin
python3 quantization/marlin/generate_kernels.py 8.0 "$dir"
wc -l "$dir/"*kernel*cu
T=/usr/local/lib/python3.14/dist-packages/torch
nvcc --static-global-template-stub=false -std=c++20 -arch=sm_80 -O3 --expt-relaxed-constexpr --expt-extended-lambda -lineinfo \
    -Xcompiler=-fPIC,-fvisibility=hidden -DUSE_CUDA -DMARLIN_NAMESPACE_NAME=tp4_mx8marlin_v1 \
    -I. -isystem "$T/include" -isystem "$T/include/torch/csrc/api/include" -isystem "$T/../nvidia/cu13/include" \
    "$dir/marlin.cu" "$dir/"sm80_kernel_*.cu -shared -L"$T/lib" -lc10 -ltorch_cpu -ltorch_cuda -lc10_cuda \
    -o /out/marlin_mxfp8.so
'
sha256sum .build/"$name"/marlin_mxfp8.so
