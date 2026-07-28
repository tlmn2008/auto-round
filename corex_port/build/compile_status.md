# 编译状态：not_applicable

auto-round 是纯 Python 包（`auto_round` + `auto_round_extension`）。

- `setup.py` 中**没有** `ext_modules` / `CUDAExtension` / `CppExtension`，`pip install` 不触发任何 C/C++/CUDA 编译。
- 仓库内的 `.cu`/`.cpp` 只存在于 `auto_round_extension/ark/`（Intel Bestla x86 CPU 后端），既不是 CUDA，也不被本包的 `setup.py` 构建，且与 CoreX(ivcore11) GPU 目标无关。
- CUDA 相关性完全来自**运行时**：依赖 PyTorch(CUDA=ivcore11) 以及可选的低比特 CUDA kernel 后端（gptqmodel/marlin/exllama/awq 等第三方包）。这些后端是外部依赖，不在本仓库编译。

因此 `compile_status = not_applicable`（按 skill 契约与 success 等价，视为编译这关通过）。

## 关键运行时环境
- torch 2.10.0+corex.4.5.0（`torch.cuda.is_available()=True`，设备名 `Iluvatar BI-V150`，capability 报 (7,1)，`is_bf16_supported()=True`）。
- 已实测：`pip install -e . --no-deps` 成功注册 `auto-round 0.15.0.dev26`（纯 Python，无编译）。
- 已实测：用 `AutoRound` 对 `Qwen/Qwen3-0.6B` 走完整 4bit W4G128 量化流程在 GPU0 上成功（见 session_notes）。
