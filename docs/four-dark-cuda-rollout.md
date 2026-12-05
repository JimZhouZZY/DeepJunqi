# 四暗军棋 CUDA 采样

`CudaBatch` 接收 CPU 布阵策略生成的合法开局。开局上传一次后，棋盘真值、公开事件和每席棋种支持留在 GPU。一次 `read()` 输出当前行动席的模型输入及升序的合法动作 ID。指定 `viewer` 可以检查其他席位的观测，动作 ID 仍按当前行动席旋转。网络可以将采样所得的 `int32` 动作张量直接交给 `step()`。观测缓冲会在下一次读取时覆盖。

裁判保留最近 256 步公开历史，新建 Ataraxos 行棋网络默认读取最近 64 步。候选集在 GPU 上持续维护，保留更早公开事件已经排除的棋种。CPU 和 CUDA 共用单种库存与二种候选集合的收紧规则。默认合法动作缓冲宽度为 640，由空盘上至多 18 枚普通可移动棋子与 3 枚工兵占据不同起点的可达数给出上界。`check()` 会报告超宽、非法动作或候选矛盾。模型每一步只读该批实际需要的动作宽度。

`capture_counts` 由 GPU 裁判随棋子维护，并随棋盘旋转输出为 `(batch, 129)` 的 `uint8` 张量。启用累计击败数的模型需要支持 `junqi_cuda_read_with_capture_counts` 的 CUDA 共享库。读取旧模型可以继续使用旧版 `junqi_cuda_read` 接口。

双暗通过同一个 `junqi.judge.CudaBatch` 接口和 `ruleset="two-dark-v1"` 使用独立的 CUDA 裁判，历史环为 64 步。[双暗构建与训练](two-dark-handoff.md)

## 运行

用 GCC 的 C++20 模式编译原有棋盘拓扑，用 CUDA Toolkit 编译 GPU 状态机。PyTorch 在运行时以自身 stream 调用共享库。

```bash
NVCC=/usr/local/cuda-12.6/bin/nvcc CUDA_ARCH=sm_61 bash utils/build_cuda.sh
export PYTHONPATH=src:.:build-model
python tests/cuda/check_rollout.py --library build-cuda/libjunqi_cuda_rollout.so
```

CPU 裁判对照会跑完随机对局，逐步检查合法动作、行棋时钟、公开历史和四个席位分别可见的棋子信息。可用 `--scenarios PATH` 加载自己的裁判棋谱，逐步核对记录走法后继续对局。

CPU 裁判采样可用 `--profile-rollout-updates 1 --profile-rollout-skip 1` 将启动或恢复后的第二轮分段耗时写入 `metrics.jsonl` 的 `rollout_profile` 字段。CUDA 裁判采样通过 `--cuda-judge-library` 启用。它将选招和裁判推进留在同一个 CUDA stream，分批将完整轨迹传给 PPO。在支持原生 BF16 的 GPU 上可指定 `--precision bf16`。网络前向使用 BF16 自动混合精度，PPO 损失与 Adam 保持 FP32。

引擎与带模型的采样测速使用同一份布阵和动作序列。带模型时脚本校验 CPU 与 CUDA 采样动作逐项一致。测速覆盖指定步数的采样窗口，分母只计实际落子。

```bash
python utils/benchmarks/benchmark_cuda_rollout.py --library build-cuda/libjunqi_cuda_rollout.so \
  --setup /path/to/train.json --checkpoint /path/to/checkpoint.pt
```

## EIT 长跑与 Titan 评测

在 EIT 构建 `sm_80` 共享库，并将 CPU 扩展放在同一代码版本的 `build/` 下。八卡启动脚本读取运行目录下的 `inputs/train.json`，将 64 步纯自博弈写入 `trainer/obs64/`。每卡每轮完成 1,536 局，PPO 小批次为每卡 2,048 条样本，使用融合 Adam 和 NCCL P2P。目录保留初始权重、最近的完整训练状态，以及每四次更新保存的推理权重。之后重新运行脚本可从该目录的 `latest.pt` 恢复。

```bash
NVCC=/usr/local/cuda/bin/nvcc CUDA_ARCH=sm_80 bash utils/build_cuda.sh
bash utils/eit/train.sh /path/to/run
```

EIT 启动配置对静默和棋按终局在场棋子数扣 `0.5 × 在场数 / 100`，同一扣分用于两队。PPO 的三分类价值目标仍保留和棋标签，额外的价值头预测扣分的期望。评测沿用正式棋规，和棋计半分。

直接运行行棋训练时，CPU 与 CUDA 裁判共用终局回报。`--quiet-draw-penalty 0` 关闭静默扣分，局长参数仍可独立启用。启用静默扣分时，`--quiet-draw-penalty-basis` 可选 `remaining-pieces`（剩余棋子比例）或 `collisions`（距指定交战次数的缺口比例）。

四暗 Ataraxos PPO 可用 `--max-plies 800 --length-penalty-start 500` 启用局长规则。胜方、负方、普通和棋和静默和棋先按各自的基础回报 `r` 结算。500 步以内使用 `r`，第 `n` 步结束且 `500 < n < 800` 时使用 `r - (r + 1) * (n - 500) / 300`。负方始终为 `-1`。同一步数下，胜局回报高于和棋，静默和棋先按配置计入基础扣分，再应用局长规则。达到第 800 步时采样终止，四席回报均为 `-1`，包括此前已经退场的席位。`metrics.jsonl` 用 `length_cutoffs` 单列截断局数。评测按正式棋规计分。

使用 `--allow-pass` 时，CPU 和 CUDA 自博弈将跳过加入策略的合法动作，并采用与分析棋盘相同的每席额度、第五次退场和被堵判定。GPU 合法动作缓冲多留一个槽位。跳过占一手，计入连续未交战步数。PPO 使用公开的跳过历史和各席余量，并学习何时选跳过。`metrics.jsonl` 同时记录 `pass_actions` 和 `pass_limit_eliminations`。已有模型可以通过 `--warm-start` 加载后启用跳过，新增部分以旧推理先验为起点。EIT 交接包还迁移完整断点，保留旧参数的 Adam 状态和更新编号。

Titan 的 `utils/titan/eit_adaptive_eval.sh` 以新发布的编号权重为候选，使用留出阵型、种子 `2026111399` 和 256 对换边对局。强启发先担任对手。当连续三个完整快照评测的得分均严格超过 80%（胜记 1 分，和记半分），第三个权重会冻结为后续对手。同一配对的两局共享绝对席位阵型和先手，以候选互换队伍验证座位影响。报告包含胜和负、得分、配对置信区间、静默和棋率和平均每局步数。评测中途退出时可以从已完成的分片继续。
