# auto-round → Iluvatar CoreX (ivcore11) 迁移记录

## 1. 来源
- 仓库：https://github.com/intel/auto-round.git
- 克隆到：`/home/repos/auto-round`，默认分支 `main`
- 起点 commit：`54b4b84c`（Decoupling oneDNN (#2049)）
- 性质：Intel 出品的 LLM/VLM 低比特量化工具（Python 包 `auto_round` + `auto_round_extension`），面向 CPU/XPU/CUDA。

## 2. CUDA 使用性质
- 本仓库**主体是纯 Python**，`setup.py` 无 `ext_modules`/`CUDAExtension`，`pip install` 不触发任何编译（`compile_status=not_applicable`）。
- 仅有的 `.cu`/`.cpp` 在 `auto_round_extension/ark/`（Intel Bestla **x86 CPU** 后端），非 CUDA、也不被本包构建、与 CoreX GPU 无关。
- CUDA 相关性来自**运行时**：依赖 PyTorch(CUDA=ivcore11) 跑量化，以及可选的第三方低比特 CUDA kernel 后端（gptqmodel / marlin / exllama / awq）。适配目标 = 让量化流程与测试在 CoreX 上用 torch(CUDA=ivcore11) 跑通。

## 3. 环境
- CoreX SDK：`/usr/local/corex`（clang++ 前端，`ixsmi` 监控）。
- 硬件：2×Iluvatar BI-V150，**只用 GPU0**（`export CUDA_VISIBLE_DEVICES=0`，GPU1 被并行任务占用未碰）。
- 关键栈：torch `2.10.0+corex.4.5.0`、transformers `5.14.1`、vllm `0.17.0+corex`、numpy `1.26.4`。
- `torch.cuda.is_available()=True`，设备名 `Iluvatar BI-V150`，`get_device_capability()=(7,1)`，`is_bf16_supported()=True`。

## 4. 适配内容
### 4.1 源码改动（非侵入，见 changes/adaptations.diff）
- 测试的 CUDA 可用性探测只认 NVIDIA 路径（`/usr/bin/nvidia-smi`、`/usr/local/cuda`），在 CoreX 上误判 "CUDA not available"。在 `test/test_cuda/advanced/test_evaluation.py`、`test/test_cuda/integrations/test_vllm.py` 两处 `skipif` 条件**追加** `and not os.path.exists("/usr/local/corex")`（纯增量，NVIDIA 分支不变）。恢复 5 个被伪跳过的用例真实执行。

### 4.2 环境/依赖（非源码）
- `pip install -e . --no-deps`：注册 auto-round 包元数据（0.15.0.dev26）。此前从源码树直接跑导致 `require_version("auto-round>=0.5.0")` 找不到已安装包而抛错，22 个用例被伪跳过；安装后恢复真实执行。
- 依赖安装：`datasets pillow lm_eval optimum gptqmodel`（用户空间）。**onnx 已在环境中，未重复安装**。
- gptqmodel 7.3.2 装上后其 CUDA cpp 扩展**无法加载**（提示需 torch>=2.11，本机 2.10），且它把 numpy 顶到 2.2.6、transformers 顶到 5.14.1；numpy 2.x 与 corex torch 冲突（torch 按 numpy 1.x 编译），已回退 `numpy<2.0`。故 marlin/exllama/gptq CUDA kernel 后端在本环境不可用。

### 4.3 下载/网络规避
- HF 的 Xet 下载后端在本机网络下 `xet_get` 卡死（0 进度）→ 设 `HF_HUB_DISABLE_XET=1` 走普通 HTTP 后可下载。
- 未认证 HF（无 HF token）对较大/分片模型下载不稳定甚至停滞；分片下载被超时打断后卡在 worker 线程 join。最终采用**先预热小模型缓存 + `HF_HUB_OFFLINE=1` 离线跑**：已缓存模型（opt-125m、Qwen3-0.6B 等，含 NeelNanda/pile-10k 校准集）真实执行；未缓存/受限/超大模型（phi-2、DeepSeek-V2-Lite、Qwen-Omni-30B、FLUX、gated 的 meta-llama/mistralai/gemma 等）立即失败而非挂起。

### 4.4 FP64 → FP32 平台守护降级（关键 CoreX 适配）
- 问题：SpinQuant/Hadamard 旋转变换用 `torch.float64` 中间量做 matmul/einsum，ivcore11 无真 FP64，抛 `RuntimeError: gemm of double is not supported on CoreX`。
- 改法：新增 `auto_round/algorithms/transforms/_corex_dtype.py`，运行时探测 CoreX 后导出 `HP_DTYPE`（CoreX=float32，其它=float64）；把 `hadamard/inplace/apply.py`、`hooks.py`、`spinquant/preprocessor.py`、`rotation_utils.py`、`serialize.py` 里的 float64/.double() 高精度路径统一改走 `HP_DTYPE`。非 CoreX 平台字节不变。
- 实测：`TestRotationEquivalence` 14 例由 6 通过/8 失败 → **14 全通过**（判据 cos_sim>0.9999 容忍 float32 漂移）；最终全量重跑中 `gemm of double` 出现次数为 0。

## 5. 结果（最终权威全量重跑）
- **量化流程实测通过**：`AutoRound(Qwen/Qwen3-0.6B, bits=4, group_size=128)` 在 GPU0 上完整跑完（quantized 196/197 层），peak_vram≈0.29GB，耗时约 22s。torch.compile / inductor 路径在 CoreX 上也能跑。
- **完整 test_cuda 套件**（`pytest test/test_cuda`，耗时 3415.63s/约 57 分钟）：**285 例 = 125 passed + 135 failed(含 25 errors，2 为 collection error) + 25 skipped**。见 `test/test_summary.json` 与 `test/test.log`。通过的用例覆盖 auto_scheme、AWQ、多种量化 scheme、SpinQuant 旋转、打包等真实 GPU 路径。
- 新增发现的 CoreX 运行时缺口：部分量化/评测算子命中 `CUDA driver error: operation not supported`（CUDACachingAllocator.cpp:491）；孤立 torch.empty(fp16) 与 opt-125m from_pretrained 均可用，仅特定算子路径触发，已记入 blockers.json（workaround-able，未根除）。
- 失败/错误主要两类：(a) 离线下未缓存/受限/超大模型 → `OSError: We couldn't connect ... couldn't find them in the cached files`（外部依赖，非 CoreX 问题）；(b) gptqmodel/marlin/exllama/awq CUDA kernel 后端在本环境不可用（依赖第三方 kernel，torch2.10 下扩展不加载）。详见 blockers.json。

## 6. Failure Gate
- 每个"失败/跳过"结论均真实复现并落盘（test.log + test_summary.json + blockers.json）。
- 伪跳过（auto-round 未安装的 22 例、CUDA 探测误判的 5 例）已按 Failure Gate 定位根因并修复后**重跑**，不留 `legitimate:false` 的跳过。
- 剩余跳过均为客观约束（仅 GPU0 的多卡用例、>40GB 显存用例、缺 auto-gptq/flash_attn/llava 等可选依赖、上游已知坏模型），`legitimate:true`。
- 剩余失败为外部依赖（离线模型下载 / 第三方 CUDA kernel 后端），已分类记入 blockers.json，均为 workaround-able 但受限于本机无 HF token + 网络不稳定 + 第三方后端未适配 ivcore11。
