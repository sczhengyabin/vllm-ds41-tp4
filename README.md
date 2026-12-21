# vllm-ds41-tp4

针对 **4 张 A100 PCIe 80 GB、两对 NV4 直连** 的 DeepSeek V4.1 Flash 单用户推理优化。基于 [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80)，保留 TP4、DSpark 自适应验证、Engram CPU 卸载和 LMCache。默认思考模式下，同机对话与代码生成从 **232.90 提升到 273.52 token/s（+17.44%）**。

[镜像与版本](https://github.com/sczhengyabin/vllm-ds41-tp4/pkgs/container/vllm-ds41-tp4) · [LMCache 联合部署](#vllm-与-lmcache-联合部署) · [同配置 Compose](models/deepseek-v4.1-flash/tp4-n/compose.yml) · [源码、测试和构建](models/deepseek-v4.1-flash/tp4-n/) · [原项目说明](README.upstream.md)

## 配置区别

对照原作者的无 NVLink、纯 PCIe 配置，本机有两对 NVLink 直连。上游软件本身也[支持 NVLink 和 PCIe 自动识别](models/deepseek-v4.1-flash/README.md)。本 fork 专门针对组内快、跨组慢的混合连接调整通信和计算分工。

| 项目 | 上游纯 PCIe 场景 | 本仓库 N1 |
| --- | --- | --- |
| 卡间连接 | GPU 间通过 PCIe P2P 通信 | GPU 0 ↔ 3、1 ↔ 2 各一条 NV4 通路，跨组走 PCIe |
| 卡序 | 不依赖 NVLink 配对 | 按 PCI 总线顺序编号，示例为 0,3,1,2 |
| 模型 | [上游基准](models/deepseek-v4.1-flash/docs/BENCHMARKS.md)使用 Flash-1017 | Flash-1214，原始权重，1,048,576 上下文 |
| 目标 | 覆盖多种并行方式和负载 | 单机 TP4、单用户对话和代码、每卡 200 W |

```text
逻辑 rank     0  === NV4 ===  1       2  === NV4 ===  3
物理 GPU      0               3       1               2
                 第一组      <-- PCIe -->      第二组
```

先用 `nvidia-smi topo -m` 和 `nvidia-smi --query-gpu=index,pci.bus_id --format=csv` 核实连接。保证进程看到的第 1、2 张卡配成一对，第 3、4 张配成另一对，并支持跨组 P2P。卡号不同请调整 GPU_ORDER。纯 PCIe、四桥环形和五桥链式未在本版本验证。

## 直接拉取镜像

```bash
docker pull ghcr.io/sczhengyabin/vllm-ds41-tp4:n1
```

已把 24 个 Python 模块、11 个 SM80 原生库和通信参数打进镜像。已有同配置服务可只换推理镜像，保留权重、缓存和启动参数。先移除旧版 vLLM 补丁挂载及与[镜像默认值](models/deepseek-v4.1-flash/tp4-n/Dockerfile)冲突的环境变量，否则它们会覆盖镜像内的优化。镜像不含模型权重、API 密钥和 LMCache 服务端。

新部署使用 Linux x86-64、NVIDIA Container Toolkit 和 Docker Compose。准备好模型目录，缓存盘预留空间，示例 LMCache 二级缓存上限为 500 GB。模型通过只读目录挂载，实例沿用本机已有的 GPU 功耗设置。

```bash
mkdir -p ds41/cache/{vllm/tmp,triton,lmcache}
cd ds41
curl -fL https://raw.githubusercontent.com/sczhengyabin/vllm-ds41-tp4/n1/models/deepseek-v4.1-flash/tp4-n/compose.yml -o compose.yml
export MODEL_ROOT=/path/to/models
export GPU_ORDER=0,3,1,2
export VLLM_API_KEY="$(openssl rand -hex 32)"
test -f "$MODEL_ROOT/deepseek-ai/DeepSeek-V4.1-Flash-1214/config.json" && \
  docker compose config --quiet && docker compose pull && docker compose up -d
docker compose logs -f lmcache vllm
```

示例默认只监听本机 8000 端口。请妥善保存密钥，后续执行 Compose 命令时沿用相同环境变量。服务就绪后用以下命令检查模型列表。模型别名为 `deepseek`。

```bash
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" http://127.0.0.1:8000/v1/models
```

## vLLM 与 LMCache 联合部署

推荐使用上面的 [N1 Compose](models/deepseek-v4.1-flash/tp4-n/compose.yml)。一次 `docker compose up -d` 会启动两个容器，等 LMCache 健康检查通过后再启动 vLLM。已有这套服务的机器可以直接跳到下面的连接检查。

| 服务 | 镜像 | 用途 |
| --- | --- | --- |
| `vllm` | `ghcr.io/sczhengyabin/vllm-ds41-tp4:n1` | 对外提供 8000 端口，运行 TP4 和 DSpark，内含 LMCache 连接器 |
| `lmcache` | `ghcr.io/canoziia/vllm-sm80/lmcache-server`，Compose 固定到已验证的 SHA-256 摘要 | 独立管理主机内存和磁盘上的 KV 缓存，供相同前缀复用 |

LMCache 主要减少多轮对话、长文档和代码问答中相同前缀的重复预填充。前后两组性能测试都启用了 LMCache，首页的 17.44% 是算子和通信等改动的综合收益。

### 两个容器怎样配合

```text
客户端 → vllm:8000 → GPU 前缀缓存
                       ↕ LMCacheMPConnector
                 lmcache:5556 → L1 主机内存 ↔ L2 本地磁盘
```

- 两个服务在同一台主机、同一 Compose 网络内，均使用 `ipc: host` 和 `pid: host`。vLLM 通过服务名访问 `lmcache:5556`。容器里的 `127.0.0.1` 只指向该容器自身。
- vLLM 启用 `--enable-prefix-caching`，`--prefix-cache-retention-interval=1024` 与服务端的 `--chunk-size=1024` 对齐。连接器角色为 `kv_both`，可存入和取回 KV。两端传输模式均为 `engine_driven`。
- L1 用 `--l1-size-gb=8` 分配 8 GiB 主机内存。L2 使用 `fs_native`，宿主机 `./cache/lmcache` 挂到容器 `/lmcache-l2`。默认上限 500 GB，按磁盘空间调整 `--l2-adapter` 中的 `max_capacity_gb`。建议用本地 NVMe，启动前创建可写目录。
- L2 设置了 `adopt_existing=true`。同一配置重启时保留该目录。切换模型或不兼容的缓存布局时换用独立目录。缓存可能包含请求内容，请限制目录访问权限。

### 已有同机 LMCache 时

保留已有服务和缓存目录，确保它与 vLLM 共用 Docker 网络，服务名或网络别名为 `lmcache`。在已有 vLLM 的 `command` 列表里核对以下三项，已存在的参数直接替换，避免重复。

```yaml
- --enable-prefix-caching
- --prefix-cache-retention-interval=1024
- '--kv-transfer-config={"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"lmcache","lmcache.mp.port":5556,"lmcache.mp.mp_transfer_mode":"engine_driven"}}'
```

若现有服务名不同，修改 `lmcache.mp.host`。若服务由另一个 Compose 项目管理，需要将 vLLM 加入现有服务所在的外部网络，移除示例里的 `lmcache` 服务和对应的 `depends_on`，先确认已有服务健康。不要同时启动两个同名共享内存池或让两个进程写同一个 L2 目录。

### 检查连接和实际命中

以下命令在 N1 的 `compose.yml` 所在目录执行，沿用启动时的环境变量。5556 和 18556 均不需要映射到宿主机。状态接口只在 LMCache 容器内监听。

```bash
docker compose ps
docker compose exec -T lmcache curl -fsS http://127.0.0.1:18556/status
docker compose exec -T vllm python3 -c 'import socket; socket.create_connection(("lmcache", 5556), 3).close(); print("LMCache TCP OK")'
docker compose logs --tail 300 vllm | grep -iE 'LMCache|External prefix cache hit rate'
```

1. 两个服务应为 `healthy`。状态返回的 `is_healthy` 应为 `true`、`chunk_size` 为 1024，`storage_manager.l2_adapters` 中应有健康的磁盘适配器。
2. 若 TCP 检查失败，先核对两个容器的网络、服务名和 5556 端口。若 L2 异常，检查挂载目录权限及剩余空间。
3. 使用有相同长前缀的多个请求观察日志，公共前缀至少覆盖一个完整的 1024 token 分块。普通 `Prefix cache hit rate` 可能来自 GPU 本地缓存。查看 `External prefix cache hit rate` 判断外部缓存是否命中。若 GPU 已命中全部可复用前缀，外部命中率可以为零。

## 改动与收益

| 环节 | N1 的改动 |
| --- | --- |
| 四卡通信 | 小消息 AllReduce 从四轮缩短到三轮，组内交换、跨组交换半行、组内补全。按卡对重排 AllGather 的传输顺序。 |
| 注意力投影 | 两张直连卡按列分担 Q/KV 投影，接收结果时合并 RMSNorm，减少重复计算。 |
| 权重读取 | 针对单用户常见的 4 到 6 行验证，无损重排 FP4 专家和部分 MXFP8 权重，按激活专家数选择分块。 |
| MoE 调度 | 路由分桶，提前执行共享专家和残差计算，减少等待。 |
| 输入与长上下文 | 并行分词、Engram 分块 DMA、稀疏 MLA 减少重复计算、多行查询复用键页并稳定筛选索引。 |

| 负载 | 同机优化前 | N1 | 提升 |
| --- | ---: | ---: | ---: |
| 对话 | 218.40 | 256.64 | +17.51% |
| 代码 | 248.37 | 291.52 | +17.37% |
| 综合 | 232.90 | 273.52 | +17.44% |

单位为生成 token/s，计入思考 token。对照前后均用两对 NV4 和相同的 DSpark 策略，最多 5 个草稿 token。18 对短请求的输出和验证轮数一致，每轮验证从 9.364 ms 降至 7.975 ms。首包从 99.8 ms 增至 102.7 ms，计入首包后全程提速 16.36%。测试使用 N1 挂载版，发布镜像收录相同的 35 个文件。百分比仅反映同机软件优化，不能用来推算加装桥的收益或与原作者的不同测试直接比较。
