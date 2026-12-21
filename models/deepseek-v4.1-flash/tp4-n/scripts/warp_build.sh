#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?name}
image=${TP4_IMAGE:?Run make from tp4-n}
docker run --rm --network none --pull never -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES='' -e HOME=/tmp \
    -u "$(id -u):$(id -g)" -v "$PWD/src:/src:ro" -v "$PWD/.build:/out" -w /src \
    --entrypoint nvcc "$image" -std=c++20 -O3 --expt-relaxed-constexpr -lineinfo -arch=sm_80 --ptxas-options=-v \
    -Xcompiler=-fPIC --shared "$name.cu" -o "/out/$name.so"
sha256sum ".build/$name.so"
