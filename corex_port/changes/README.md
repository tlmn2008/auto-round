# CoreX 适配改动说明

本次迁移对上游源码的改动**极小**，且均为非侵入式（红线5）。完整 diff 见 `adaptations.diff`。

## 改动清单

### 1. 测试 CUDA 可用性探测识别 CoreX（2 处）
- 文件：`test/test_cuda/advanced/test_evaluation.py`、`test/test_cuda/integrations/test_vllm.py`
- 原逻辑：`skipif(not exists("/usr/bin/nvidia-smi") and not exists("/usr/local/cuda"))`，只认 NVIDIA 路径。CoreX 上 `nvidia-smi`→`ixsmi`、CUDA 装在 `/usr/local/corex`，导致在明明 CUDA 可用（`torch.cuda.is_available()=True`）的 CoreX 机器上被误判为 "CUDA not available" 而跳过。
- 改法：在原条件基础上**追加** `and not os.path.exists("/usr/local/corex")`。纯增量：NVIDIA 检测分支字节不变，仅在 CoreX 平台额外放行。共影响 5 个用例（3 个 eval + 2 个 vllm），使其从"伪跳过"恢复为真实执行。
- 上游友好度：additive guard，不回归 NVIDIA/CPU/XPU 路径。更彻底的做法是直接用 `torch.cuda.is_available()`（平台无关），已在 notes 中建议。

### 2. SpinQuant/Hadamard 旋转变换 FP64 → FP32 平台守护降级
- 文件：`auto_round/algorithms/transforms/_corex_dtype.py`（新增）、`hadamard/inplace/apply.py`、`hadamard/inplace/hooks.py`、`spinquant/preprocessor.py`、`spinquant/rotation_utils.py`、`spinquant/serialize.py`
- 问题：旋转/哈达玛变换用 `torch.float64` 中间量做 matmul/einsum，在 ivcore11 上触发 `RuntimeError: gemm of double is not supported on CoreX`（硬件无真 FP64）。导致 SpinQuant R2/R3/R4、`test_rotation_equivalence`、`test_random_transform_mxfp4_quant_infer` 等崩溃。
- 改法：新增 `_corex_dtype.py`，探测 CoreX（`/usr/local/corex` 路径 / `COREX_PATH` / 设备名含 Iluvatar/BI-V），导出 `HP_DTYPE`：**CoreX 上取 float32，其它平台仍取 float64**（NVIDIA/CPU/XPU 行为字节不变）。把上述 5 个文件里的 `torch.float64`/`.double()` 高精度计算路径统一改走 `HP_DTYPE`。
- 效果实测：`TestRotationEquivalence` 14 个用例由 6 通过/8 失败 → **14 全通过**（测试本身用 cos_sim>0.9999 度量，明确容忍 float32 漂移，故降级后精度仍达标）。
- 上游友好度：平台守护 + 默认路径 float64 不变，属可直接回上游的 guarded 改动（needs_guarding→接近 ready）。

## 非源码改动（环境/运行方式，未进 git）
- `pip install -e . --no-deps --no-build-isolation`：把被测的 auto-round 注册为已安装包（版本 0.15.0.dev26）。此前从源码树直接跑，`importlib.metadata` 找不到 `auto-round`，导致 `require_version("auto-round>=0.5.0")` 抛错、22 个用例被伪跳过。安装后恢复真实执行。这是测试基础设施修复，不涉及仓库源码。
- 运行期环境变量：`CUDA_VISIBLE_DEVICES=0`（只用 GPU0）、`HF_HUB_DISABLE_XET=1`（规避 HF Xet 下载后端在本机网络下的卡死）、`HF_HUB_OFFLINE=1`（离线跑，未缓存/受限模型快速失败而非挂起）。
