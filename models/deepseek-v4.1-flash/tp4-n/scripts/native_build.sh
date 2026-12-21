#!/bin/bash
set -eu -o pipefail
# Compile from a separate directory, without model mounts or GPU access.
cd "$(dirname "$0")/.."
kind=${1:?native subdir}
name=${2:?variant}
mkdir -p ".build/$name"
args=(--verbose)
if [[ $kind = dsv41_dense_mxfp8 ]]; then args=(/src/dense_mxfp8.cu); fi
image=${TP4_IMAGE:?Run make from tp4-n}
docker run --rm --network none --pull never -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES='' \
    -e MAX_JOBS=3 -e HOME=/tmp -u "$(id -u):$(id -g)" \
    -v "$PWD/src/$name:/src:ro" -v "$PWD/.build/$name:/out" -w /src \
    --entrypoint bash "$image" /src/build.sh /out "${args[@]}"
sha256sum ".build/$name"/*.so
