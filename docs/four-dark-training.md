# 四暗行棋与布阵训练

四暗有三类训练目标。行棋策略在合法走法中选招，布阵策略按顺序放置棋子，信念网络根据单席观测推断其余三席的身份。行棋与布阵分别保存权重，训练其中一个时可以固定另一个。信念训练独立取帧，见[自回归信念接口](four-dark-python-api.md#信念网络)与 [Alex_JEPA](four-dark-alex-jepa.md)。

[快速开始](../README.md#快速开始) · [训练沿革](four-dark-training-history.md) · [行棋实现](../src/junqi/move_train.py) · [布阵实现](../src/junqi/setup_train.py) · [奖励实现](../src/junqi/rewards.py)

## 行棋网络

`junqi.move_train` 默认使用小型图网络。指定 `--architecture ataraxos` 后，Transformer 同时编码 129 个棋盘格和 1 个价值 token。源格和目标格的向量经投影后做点积，策略在合法动作上归一化。价值头从行棋席所属队伍的视角预测负、和、胜。输入编码见[走棋网络的历史输入](four-dark-python-api.md#走棋网络的历史输入)。

| 新建训练配置 | 图网络 | Ataraxos |
| --- | --- | --- |
| 结构 | 宽度 48 | 宽度 384，8 层、8 头，前馈层宽度 1536 |
| `--history-limit` | 16 手 | 64 手，上限 256 |
| 累计击败数 | 关闭 | 开启，可用 `--no-capture-counts` 关闭 |
| 价值 | 标量 | 胜和负分类，可附加扣分预测 |

同样的主干宽度并不保证参数量一致。以 8 层 Ataraxos 为例，64 手历史、带击败数且未启用跳过时有 14,616,963 个参数。第 18118 代使用 256 手历史，主网络有 14,764,419 个参数，另存的 `pass_policy` 有 395,137 个参数。加载时按断点记录的配置构造网络。

## 采集对局

`--envs` 指定每个进程的并行局数。每轮先固定策略完成一批棋局，再优化网络。下面用 GPU 跑行棋网络，CPU 裁判负责推进棋局。

```sh
python -m junqi.move_train --ruleset four-dark-v1 --architecture ataraxos --device cuda --output-dir runs/move --envs 16 --updates 8 --greedy-fraction 0
```

- **对手**。`--greedy-fraction` 控制混入固定对手的对局比例，默认 0.5。设为 0 时四席都由学习策略控制，分别读取自己的观测。`--opponent` 指定一个对手，`--opponent-pool` 可指定对手池。
- **布阵**。省略 `--setup-policy` 时由裁判生成随机合法阵型。传入阵型池或布阵权重后，`--random-setup-fraction` 控制另行使用随机阵型的比例。
- **教师模仿**。`--imitation-updates` 默认为 0。启用时先对 `--teacher` 选出的走法做交叉熵训练，再转入 PPO。旧训练线使用过的教师和轮次见[训练沿革](four-dark-training-history.md#早期-ataraxos)。
- **跳过**。`--allow-pass` 适用于无模仿阶段的 Ataraxos PPO。裁判加入跳过动作并维护每席额度，网络读取跳过历史和剩余额度。第 5 次跳过导致退场，详见[规则](four-dark-rules.md#跳过)。日志记录 `pass_actions` 和 `pass_limit_eliminations`。

## Ataraxos 的更新目标

### 按席位计算回报

把同一席的决策按时间串起来。记 $t'$ 为该席下一次行动，$p_t$ 为预测的负、和、胜分布，$V_t$ 为胜率减负率并扣除预计罚分。终局时，最后一次决策的分类目标 $Y$ 取实际赛果的独热向量，标量回报 $G$ 取本队训练收益。已退场的席位也跟随队伍结算。

$$
Y_t=0.2p_{t'}+0.8Y_{t'},\qquad
G_t=0.5(V_{t'}+G_{t'})+\Delta_t,\qquad
A_t=G_t-V_t .
$$

默认 $\Delta_t=0$。开启 `--terminal-material` 后，在有同席后继的决策上加入两队子力差的变化，乘以该系数并除以开局单队子力 228。`--headquarters-material` 控制大本营内棋子的计价比例，默认 1。此项只影响策略优势。

### PPO 与正则

`--advantage-quantile` 默认 0.75。以全体样本的绝对优势分位数和 0.01 中较大者为门槛，保留达到门槛的决策。多卡时先跨进程计算分位数。记 $\rho_t$ 为当前策略对采样策略的所选动作概率比，$\epsilon$ 为 `--clip`。

$$
L_{\rm PPO}=-\mathbb E_t\min\bigl(\rho_t A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t\bigr).
$$

| 损失项 | 调节方式 |
| --- | --- |
| 采样策略 KL | `--target-kl` 乘以当前策略到采样策略的 KL 散度，新建 Ataraxos 默认系数 0.1 |
| 合法走法先验 KL | `--damping` 初值 0.05，先验对可动棋子等权，再对该子的合法落点等权。可用 `--damping-end` 和 `--damping-updates` 退火 |
| 熵 | 从总损失扣除 `--entropy` 乘以策略熵，新建 Ataraxos 默认为 0 |
| 价值和罚分 | 胜和负分布用分类目标训练，静默与局长扣分由辅助头学习 |
| 真人走法监督 | 提供复盘批次并启用相应权重时，另外加入真人实走的负对数概率 |

先均匀选子、再均匀选落点只用于构造正则项的参考分布。行棋网络直接对合法动作打分，一次前向即可同时评估所有起点和落点。以上 KL 在训练时约束策略更新。推理时如何结合搜索估值和网络先验，见[搜索接口](four-dark-python-api.md#推理时搜索)。

## 终局奖励与惩罚

胜、和、负的基础收益 $z$ 分别为 $1,0,-1$。以下静默和局长选项用于无模仿阶段的 Ataraxos PPO，评测仍按胜 1 分、和 0.5 分、负 0 分计算。

### 静默和棋

先算 $r=z-cq$。$c$ 是 `--quiet-draw-penalty`，默认 0。只有静默和棋才计算 $q$，其余取零。`--quiet-draw-penalty-basis` 支持三种口径。

| 取值 | $q$ |
| --- | --- |
| `collisions`（默认） | $\max(0,K-C)/K$，$C$ 为交战次数，`--quiet-draw-collision-limit` 指定 $K$，默认 10 |
| `remaining-pieces` | 全场剩余棋子数除以 100，两队相同 |
| `opponent-pieces` | 敌队剩余棋子数除以 50，按队计算 |

### 局长

`--max-plies` 默认 0，直接使用 $r$。设上限 $M>0$ 时，`--length-penalty-start` 指定起点 $S$，默认 500，满足 $0\le S<M$。第 $n$ 手结算时令 $u=\operatorname{clip}((n-S)/(M-S),0,1)$，令 $c_L$ 为 `--length-penalty`。

$$
R=\begin{cases}
r-u(r+1),&c_L=0,\\
r-u c_L,&c_L>0.
\end{cases}
$$

例如 `--max-plies 800 --length-penalty-start 500` 下，第 650 手的 $u=0.5$。沿用默认公式，胜方得 0、负方得 −1，达到上限时双方都得 −1。若再指定 `--length-penalty 0.2`，双方各扣 0.1，胜方得 0.9、负方得 −1.1。日志用 `length_cutoffs` 单列截断局数。

## 三种真人数据用法

| 数据来源 | 改变的环节 | 标签来源 |
| --- | --- | --- |
| 真人阵型池 | 从真实开局抽取布阵 | 后续自博弈的赛果 |
| 真人中盘 | 重放前缀，模型从切点接管 | 接管后的决策和新赛果 |
| 真人实走 | PPO 期间附加监督损失 | 棋谱上实际选择的合法走法 |

用 `python -m utils.build_positions --source data/replays/train --output runs/positions.npz` 建立起点库。使用 CUDA 裁判时同时指定 `--replay-start-library runs/positions.npz --replay-start-fraction 0.25`，每批选取约四分之一的对局。比例默认 0。库中保留原方向，每次建批抽取切点，逆时针的前缀先镜像到模型坐标。原棋谱在切点之后的走法和赛果不进入 PPO。

真人走法监督通过 `move_train.run(args, auxiliary=...)` 注入，提供器的 `weight(update)` 给出当前监督系数，`batch` 提供观测、合法动作及实走索引。`--opening-plies` 与 `--opening-weight` 配合提高开局样本权重，损失按权重和归一化。单独运行命令行不会注入私有数据提供器。

## 布阵训练

冻结行棋策略并对每组阵型换边评测。默认的因果 Transformer 宽度 512、4 层、8 头，共 12,638,224 个参数。每次读取已放好的前缀，按裁判给出的合法掩码选择下一格的棋种，共放置 25 枚。两局结果分别用于计算每个前缀的策略优势、胜和负及后续熵目标。损失为 PPO 加 0.1 倍行为 KL、0.5 倍分类损失和熵预测均方误差。

```sh
python -m junqi.setup_train --ruleset four-dark-v1 --checkpoint runs/move/latest.pt --output runs/setup.pt --pairs 32 --iterations 4 --device cuda
```

`--teacher-setup` 配合 `--imitation-layouts` 可先模仿已有阵型。`--initial` 从布阵权重热启动，`--resume` 恢复神经布阵训练状态。另可选 `--architecture tabular` 训练表格策略。下一轮行棋用 `--setup-policy runs/setup.pt` 载入结果。

## CUDA 裁判与多卡训练

`CudaBatch` 接收 CPU 布阵策略生成的合法开局。开局上传一次后，棋盘真值、公开事件和每席棋种支持留在 GPU。一次 `read()` 输出当前行动席的模型输入及升序的合法动作 ID。指定 `viewer` 可以检查其他席位的观测，动作 ID 仍按当前行动席旋转。网络可以将采样所得的 `int32` 动作张量直接交给 `step()`。观测缓冲会在下一次读取时覆盖。

裁判保留最近 256 步公开历史，新建 Ataraxos 行棋网络默认读取最近 64 步。候选集在 GPU 上持续维护，保留更早公开事件已经排除的棋种。CPU 和 CUDA 共用单种库存与二种候选集合的收紧规则。默认合法动作缓冲宽度为 640，由空盘上至多 18 枚普通可移动棋子与 3 枚工兵占据不同起点的可达数给出上界。`check()` 会报告超宽、非法动作或候选矛盾。模型每一步只读该批实际需要的动作宽度。

`capture_counts` 由 GPU 裁判随棋子维护，并随棋盘旋转输出为 `(batch, 129)` 的 `uint8` 张量。启用累计击败数的模型需要支持 `junqi_cuda_read_with_capture_counts` 的 CUDA 共享库。读取旧模型可以继续使用旧版 `junqi_cuda_read` 接口。

### 构建和验证

使用支持 C++20 的 GCC 与 CUDA Toolkit。以下示例面向 A100，其他设备按目标计算能力指定 `CUDA_ARCH`。先按 README 安装包含 CPU 裁判的 Python 包。

```sh
CUDA_ARCH=sm_80 bash utils/build_cuda.sh --ruleset four-dark-v1
python tests/cuda/check_rollout.py --library build-cuda/libjunqi_cuda_rollout.so
```

CPU 裁判对照会跑完随机对局，逐步检查合法动作、行棋时钟、公开历史和四个席位分别可见的棋子信息。可用 `--scenarios PATH` 加载自己的裁判棋谱，逐步核对记录走法后继续对局。

CPU 裁判采样可用 `--profile-rollout-updates 1 --profile-rollout-skip 1` 将启动或恢复后的第二轮分段耗时写入 `metrics.jsonl` 的 `rollout_profile` 字段。CUDA 裁判采样通过 `--cuda-judge-library` 启用。它将选招和裁判推进留在同一个 CUDA stream，分批将完整轨迹传给 PPO。在支持原生 BF16 的 GPU 上可指定 `--precision bf16`。网络前向使用 BF16 自动混合精度，PPO 损失与 Adam 保持 FP32。

引擎与带模型的采样测速使用同一份布阵和动作序列。带模型时脚本校验 CPU 与 CUDA 采样动作逐项一致。测速覆盖指定步数的采样窗口，分母只计实际落子。

```bash
python utils/benchmarks/benchmark_cuda_rollout.py --library build-cuda/libjunqi_cuda_rollout.so \
  --setup /path/to/train.json --checkpoint /path/to/checkpoint.pt
```

### 启动与恢复

仅指定 `--device cuda` 时网络在 GPU 上运行。启用 CUDA 裁判还需要提供布阵来源，使用纯 Ataraxos 自博弈，关闭随机阵型混入、冻结对手和教师模仿。下例使用真人阵型池 `data/train.json`。若已有解压的 JQL 文件，先执行第一条命令分出训练与留出阵型。

```sh
python -m utils.import_layouts data/jql --train-output data/train.json --holdout-output data/holdout.json --report data/layout-report.json
python -m torch.distributed.run --standalone --nproc-per-node=4 -m junqi.move_train --ruleset four-dark-v1 --architecture ataraxos --output-dir runs/ddp --device cuda --envs 16 --updates 8 --setup-policy data/train.json --greedy-fraction 0 --cuda-judge-library build-cuda/libjunqi_cuda_rollout.so
```

四卡行棋 DDP 中每卡独立采集 16 局，每轮共 64 局。筛选后各进程按最小可用样本数截齐，再同步梯度。因此总采样局数与实际参与优化的样本数要分别统计。四暗布阵训练使用单进程入口。信念训练也支持多卡，验证集需能分配到每个进程。

- `--resume runs/ddp/latest.pt` 续接优化器、随机状态和更新编号，保持进程数及训练配置一致。`--updates` 表示本次增加的更新数。`--retune-batches` 允许调整并行环境数、小批量及 CUDA 裁判库路径。
- `--warm-start` 继承行棋权重，重新开始计数和优化。旧权重可在热启动时新增跳过策略头。已有跳过头的权重需保留 `--allow-pass`。
- `--snapshot-weights-only` 让编号快照仅保存推理及热启动所需内容。完整续训使用 `latest.pt`，发布和比较模型时记录训练代数、历史窗口及规则选项。

有固定对手时，`learner_wins` 与 `opponent_wins` 分别统计学习方和对手胜场。四暗对手池的 `opponent_N_wins` 和 `opponent_N_losses` 从第 N 个对手的视角计数，和棋与步数截断单列。读旧日志时可逐行看 `learner_wins` 是否存在。缺少此字段的四暗记录中，胜负视角相反，`opponent_wins` 指学习方胜场。双暗旧日志中的 `opponent_wins` 始终指对手胜场。
