# DeepSeek V4.1 Flash · SM80 TP4 低延迟推理

本目录提供 N 版的源码和可选 Compose 配置。适用于单机四张 SM80 80 GB 卡，逻辑 GPU 0/1、2/3 分别通过 NVLink 直连，两组之间走 PCIe。需要四卡 P2P 可用。未验证其他拓扑、专家并行或流水线并行。

## 单用户实测

DeepSeek-V4.1-Flash-1214，四张 A100 PCIe 80 GB，每卡 200 W，上下文上限 1,048,576。保留 DSpark 自适应验证，最多 5 个草稿 token。对照使用同一台机器原有的 TP4 服务，已包含分层归约、Engram CPU 卸载和 LMCache。

| 默认思考模式 | 原服务 token/s | N 版 token/s | 生成提速 |
| --- | ---: | ---: | ---: |
| 对话 | 218.40 | 256.64 | +17.51% |
| 代码 | 248.37 | 291.52 | +17.37% |
| 综合 | 232.90 | 273.52 | +17.44% |

短输入，串行请求，预热后对话和代码各 3 题，每题 3 次，输出上限 512 token。每题先取中位数，再按题等权计算几何平均。生成速度包含思考 token，排除首包，18 对输出 token 和验证轮数均一致。平均每轮验证从 9.364 ms 缩短至 7.975 ms。首包从 99.8 ms 增至 102.7 ms，计入首包后全程提速 16.36%。这些数值仅适用于这组对照，采样、前缀缓存与输入长度都会影响结果。

## 实现

- 四卡小消息归约先在直连卡对内交换，再跨对交换半行，最后在对内补全。AllGather 调整传输顺序。Q/KV 投影在对内按列分工，接收时合并归一化。
- 加载时按解码访问顺序无损重排 FP4 专家和部分 MXFP8 投影权重。预填充和解码算子共用对应布局。路由分桶，提前启动共享专家和残差计算。
- 稀疏注意力减少地址计算，长上下文打分复用键页，稳定筛选候选位置。长输入使用并行分词和分块 DMA 传输。

[manifest.json](manifest.json) 将 24 个 Python 文件和 11 个原生库映射到容器路径，并列出 5 项环境变量。Python 源码按 vLLM 包路径排列。CUDA 源码在 [src](src/)，目标与源码的对应关系见 [Makefile](Makefile)。库的 SHA-256 来自发布时的构建，用于对照。重新编译可能改变二进制哈希。

## 镜像与源码构建

使用预构建镜像时，直接按[仓库首页](../../../README.md)使用本目录的 compose.yml。下面是开发者的源码重建流程。

在 Linux x86-64 主机上准备 Docker、Compose v2 或更高版本、GNU Make、Python 3 和 Bash。下列命令从仓库根目录开始。构建使用与运行时相同的上游镜像，依赖 Python 3.14、PyTorch 2.14 和 CUDA 13 的 ABI。镜像对应上游集成提交 b323be8，使用固定摘要，避免 latest 漂移。

```bash
cd models/deepseek-v4.1-flash/tp4-n
python3 overlay.py --check
image="ghcr.io/canoziia/vllm-sm80@$(python3 -c 'import json; print(json.load(open("manifest.json"))["image"])')"
docker pull "$image"
make -j2 TP4_IMAGE="$image"
python3 stage.py
docker buildx build --load -t ds41-tp4:local .
# 可选，生成挂载版配置供下面的上游 Compose 使用
python3 overlay.py > compose.n.json
```

构建容器禁用网络和 GPU，产物存放在 .build 下。生成的配置引用本机绝对路径，移动目录后要重新生成。保留整个目录供 Docker 只读挂载。修改 Python 文件后需要同步更新清单中对应的源码哈希。

发布镜像用 [N1 的原生库附件](https://github.com/sczhengyabin/vllm-ds41-tp4/releases/tag/n1) 重现验收版本。用 `python3 stage.py --archive tp4-native.tar.gz` 可以跳过 make，按清单校验全部 35 个文件并准备相同的构建目录。

## 可选的上游 Compose 挂载方式与回退

按[上游部署说明](../README.md)准备模型目录、LMCache 和本地环境变量。设置 VLLM_API_KEY、MODEL_ROOT、DSV41_MODEL_DIR 等参数，选择与模型兼容的服务配置。用 nvidia-smi topo -m 核对 NVLink 配对，按 CUDA 的 PCI_BUS_ID 顺序配置 DSV41_GPU_0 至 DSV41_GPU_3。保持 TP4、DSpark 和图模式。下列命令在上一步的 tp4-n 目录执行。

```bash
cd ..
docker compose -f compose.yml -f tp4-n/compose.n.json config --quiet
```

确认设备顺序、显存预算和模型路径后，在维护窗口执行。切换配置会重建推理服务。

```bash
docker compose -f compose.yml -f tp4-n/compose.n.json up -d
```

回退时用原有的 Compose 文件和环境变量重新创建服务，去掉 tp4-n/compose.n.json。如果原先只用上游 compose.yml，执行以下命令。

```bash
docker compose -f compose.yml up -d
```

构建和配置生成均不启动模型。已有自定义服务名可传给 `python3 overlay.py --service NAME`。不要混用不同版本的权重重排、Python 模块和原生库。
