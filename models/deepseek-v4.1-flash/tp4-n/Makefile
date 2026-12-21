.PHONY: all check
export TP4_IMAGE := $(shell python3 -c 'import json; print(json.load(open("manifest.json"))["image"])')
all: check .build/r2N/_dsv41_r2_C.abi3.so .build/fixedF/_dsv41_dense_mxfp8.so .build/moeF/_dsv4_moe_C.abi3.so .build/pick2.so .build/near2.so .build/warpidx5.so .build/bmoe4/_dsv4_moe_C.abi3.so .build/marl3/marlin_mxfp4.so .build/dense8C/_dsv41_dense_mxfp8.so .build/marl82/marlin_mxfp8.so .build/dmaCE2/_dsv41_pcie_dma_C.so

check:
	python3 overlay.py --check
	docker image inspect "$(TP4_IMAGE)" >/dev/null
	mkdir -p .build

.build/fixedF/_dsv41_dense_mxfp8.so: $(shell find src/fixedF -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh dsv41_dense_mxfp8 fixedF
	test -s "$@"

.build/dmaCE2/_dsv41_pcie_dma_C.so: $(shell find src/dmaCE2 -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh native dmaCE2
	test -s "$@"

.build/r2N/_dsv41_r2_C.abi3.so: $(shell find src/r2N -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh native r2N
	test -s "$@"

.build/moeF/_dsv4_moe_C.abi3.so: $(shell find src/moeF -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh native moeF
	test -s "$@"

.build/dense8C/_dsv41_dense_mxfp8.so: $(shell find src/dense8C -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh dsv41_dense_mxfp8 dense8C
	test -s "$@"

.build/marl82/marlin_mxfp8.so: $(shell find src/marl82 -type f) scripts/marlin8_build.sh Makefile manifest.json | check
	bash scripts/marlin8_build.sh marl82
	test -s "$@"

.build/marl3/marlin_mxfp4.so: $(shell find src/marl3 -type f) scripts/marlin_build.sh Makefile manifest.json | check
	bash scripts/marlin_build.sh marl3
	test -s "$@"

.build/bmoe4/_dsv4_moe_C.abi3.so: $(shell find src/bmoe4 -type f) scripts/native_build.sh Makefile manifest.json | check
	bash scripts/native_build.sh native bmoe4
	test -s "$@"

.build/near2.so: src/near2.cu scripts/warp_build.sh Makefile manifest.json | check
	bash scripts/warp_build.sh near2
	test -s "$@"

.build/pick2.so: src/pick2.cu scripts/warp_build.sh Makefile manifest.json | check
	bash scripts/warp_build.sh pick2
	test -s "$@"

.build/warpidx5.so: src/warpidx5.cu scripts/warp_build.sh Makefile manifest.json | check
	bash scripts/warp_build.sh warpidx5
	test -s "$@"
