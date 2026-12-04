# 双暗军棋训练与交接

双暗军棋已合入主分支。双暗 CUDA 裁判支持固定布阵的行棋训练，也支持在同一批自博弈对局上联合学习行棋与布阵。

## 从仓库根目录运行

```sh
python -m pip install -e '.[dev]'
cmake -S . -B build-check -DJUNQI_PYTHON=ON
cmake --build build-check --config Release --parallel
ctest --test-dir build-check -C Release --output-on-failure
python -m pytest -q tests/test_two_dark.py tests/test_two_dark_setup.py \
  tests/test_two_dark_setup_geometry.py tests/test_two_dark_train.py
```

训练使用 Linux 或 WSL、支持 NCCL 的 PyTorch 和 CUDA 工具链。以下示例使用 Bash。先将 `CUDA_ARCH` 设为目标 GPU 的 CUDA 架构，并将 `CUDA_VISIBLE_DEVICES` 和 `JUNQI_GPU_COUNT` 设为本次获分配的设备及数量。

```sh
bash utils/build_cuda.sh --ruleset two-dark-v1
python -m torch.distributed.run --standalone --nproc_per_node="$JUNQI_GPU_COUNT" \
  -m junqi.joint_train --output-dir runs/two-dark --envs 96 --updates 100
python -m utils.two_dark_page.build_layout_library --output runs/eval-layouts.npz --count 8192
```

在原运行目录续训时，使用 `--resume runs/two-dark/latest.pt`，并沿用网络尺寸。此文件默认每 10 次更新保存一次，里程碑及计划结束时也会保存。它保存优化器、布阵回放和 PyTorch 随机状态。每 50 次更新生成独立评测快照，保存行棋与布阵权重。

启动和恢复时为每局生成红黑两份阵型。随后只为已结束的对局重新布阵，未结束的对局沿用原阵型。`setup_pool_hash` 记录本进程当前整批开局阵型的哈希。旧日志的同名字段记录当轮预生成的阵型池。

使用独立评测进程时，将它的可见设备限制在获分配的 GPU 范围内。`REFERENCE_PT` 是同一个长期保留的可信基准文件，`REFERENCE_UPDATE` 为其真实更新编号。固定布局评测将候选与基准交换席位，以 `(胜局数 + 0.5 × 和局数) / 总局数` 计算得分。随机对手独立报告。只加载可信来源的 checkpoint。

```sh
python -m utils.two_dark_page.eval_watch --run-dir runs/two-dark \
  --reference-checkpoint "$REFERENCE_PT" --reference-update "$REFERENCE_UPDATE" \
  --layout-library runs/eval-layouts.npz
python -m utils.two_dark_page.update_dashboard --local-run-dir runs/two-dark
```

双击 `artifacts/two-dark-training-dashboard.html` 查看结果。将 `--local-run-dir` 指向训练目录或已通过其他方式取得的本地遥测目录。加 `--watch` 按间隔刷新。

## 审计结果

- 双人布阵以 25 个可部署格依序采样。黑方引擎顺序由红方格坐标镜像得到，统一处理行营、军旗、地雷和炸弹限制。布阵学习对和局使用零收益标签。
- GPU 初始隐藏棋种集合按本方大本营到前线的排号计算。战斗后只有阵亡者的身份受亮旗约束，存活司令会保留在候选集合中。GPU 观测补上棋盘坐标，铁路直行只从铁路格出发，扛旗优先于炸弹同归于尽。
- 删除双人包对未纳入分支的四人扩展符号的引用。移除行棋更新中无法到达的空分组分支，该分支引用了未定义变量。
- 训练端为评测单独保存里程碑。评测在汇总写完后标记完成，清理工具保留尚未评测的里程碑。
- 真人适配器从已安装的 Python 包加载引擎，HTTP 接口绑定本机，校验 Host 与 Origin。训练看板只从本地目录读取 JSON 遥测，HTML 和 SVG 生成成功后才替换上一个版本。

已有权重的张量形状仍可加载。CUDA 坐标特征、棋种候选集合和合法动作已修正，旧权重的得分需在新环境重测。现有运行产出的历史得分对应其原环境。

GPU 裁判对照测试从 24 个红方先行的随机布阵出发，逐步比较当前行动方的合法动作、终局状态和胜方，同时验证本席坐标及 GPU 候选掩码包含真实棋种。两端候选集合逐位相等、完整观测一致性和终局原因仍待专门用例验证。Linux 或 WSL 上完成前面的 CPU 和 CUDA 构建后，可用下列命令复现。

```sh
c++ -std=c++20 -I src/native -I src/native/cuda/two_dark \
  -I "${CUDA_HOME:-/usr/local/cuda}/include" tests/cuda/check_two_dark.cpp \
  build-check/libjunqi_two_dark.a -L build-cuda-two \
  -L "${CUDA_HOME:-/usr/local/cuda}/lib64" -ljunqi_two_cuda_rollout -lcudart \
  -o build-cuda-two/check_two_dark
LD_LIBRARY_PATH="build-cuda-two:${CUDA_HOME:-/usr/local/cuda}/lib64:${LD_LIBRARY_PATH:-}" \
  build-cuda-two/check_two_dark
```

分支提交时的交接记录为 6 项 CTest、98 项 pytest 和 42 项子检查通过。原记录在 WSL 上完成 24 局 CPU/CUDA 对照，共 8,322 个半回合。完整的多卡训练仍待验证。

## 来源和提交范围

双人原生裁判由另一个 Alphazero 工程中的 C++ 裁判移植，其中多个文件保留了上游代码。推送前需确认该工程的作者或许可证允许将代码共享到目标仓库，并按许可要求补充声明。本分支采用独立编写的 GPU 教师适配器，提交范围排除了参考压缩包、部署脚本及本地运行资料。
