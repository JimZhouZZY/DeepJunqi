# 四暗军棋 CUDA 采样原型

`CudaBatch` 接收 CPU 布阵策略生成的合法开局。开局上传一次后，棋盘真值、公开事件和每席棋种支持留在 GPU。一次 `read()` 输出当前行动席的模型输入及升序的合法动作 ID。指定 `viewer` 可以检查其他席位的观测，动作 ID 仍按当前行动席旋转。网络可以将采样所得的 `int32` 动作张量直接交给 `step()`。观测缓冲会在下一次读取时覆盖。

两种 CUDA 裁判在 `src/native/cuda/support.cuh` 共用逐席身份推断。战斗结果由各玩法判定，设备端根据走法、亮旗和可确定的战损更新库存，再收紧同一席其他棋子的候选身份。

原型保留最近 64 步公开历史，沿用 CPU 裁判的静默和棋阈值、铁路射线和工兵绕路规则。默认合法动作缓冲宽度为 512，`check()` 会报告超宽或非法动作。整批使用同一个 CUDA stream。四暗设备裁判用于校验和测速，四暗正式训练继续使用 CPU 采样器。双人训练用同一个 `junqi.judge.CudaBatch` 接口，通过 `ruleset="two-dark-v1"` 选择其设备裁判。[双人构建与训练](two-dark-release-audit.md)

## 运行

用 GCC 的 C++20 模式编译原有棋盘拓扑，用 CUDA Toolkit 编译 GPU 状态机。PyTorch 在运行时以自身 stream 调用共享库。

```bash
NVCC=/usr/local/cuda-12.6/bin/nvcc CUDA_ARCH=sm_61 bash utils/build_cuda.sh
export PYTHONPATH=src:.:build-model
python tests/cuda/check_rollout.py --library build-cuda/libjunqi_cuda_rollout.so
```

CPU 裁判对照会跑完随机对局，逐步检查合法动作、行棋时钟、公开历史和四个席位分别可见的棋子信息。可用 `--scenarios PATH` 加载自己的裁判棋谱，逐步核对记录走法后继续对局。

正式采样器可用 `--profile-rollout-updates 1 --profile-rollout-skip 1` 将启动或恢复后的第二轮分段耗时写入 `metrics.jsonl` 的 `rollout_profile` 字段。CUDA 分段增加同步，吞吐对比请关闭这项开关。

引擎与带模型的采样测速使用同一份布阵和动作序列。带模型时脚本校验 CPU 与 CUDA 采样动作逐项一致。测速覆盖指定步数的采样窗口，分母只计实际落子。

```bash
python utils/benchmarks/benchmark_cuda_rollout.py --library build-cuda/libjunqi_cuda_rollout.so \
  --setup /path/to/train.json --checkpoint /path/to/checkpoint.pt
```
