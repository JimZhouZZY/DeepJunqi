# 双人暗棋规则与模型接口

## 已实现的接口

`two-dark-v1` 使用 12 行 5 列的棋盘，两席各部署 25 枚棋子，按 `起格 × 60 + 终格` 编号走法。夺旗或对方无合法动作可获胜。CPU 裁判先结算胜负；仍在进行的对局依次检查 1000 半回合上限、连续 200 半回合无交战、同一局面第三次出现。四暗的组队、席位淘汰和静默判和另见[四暗规则](four-dark-rules.md)。

`junqi_two_dark` 提供 CPU 裁判，`perfect_state()` 和 `load_board_state()` 供可信的重放与测试使用。本席通过 `observation(player)` 获得可见棋面，通过 `piece_support(player)` 取得身份候选。双人 CUDA 批量后端输出本席朝向的 `cells`、`history`、`global`、`piece_support`，以及填充后的合法动作和有效数量。CPU 的 14 通道特征平面与 GPU 行棋网络输入各有自己的格式。

```python
from junqi.judge import two_dark

game = two_dark.Environment()
game.reset_random()
board = game.observation(two_dark.RED)
actions = game.legal_actions(two_dark.RED)
```

双人行棋网络保留格点 token、注意力层、合法走法的 query/key 打分和负／和／胜价值头。固定布阵 PPO 支持同席后继的分类 λ 回报、标量 GAE、优势筛选和 EMA。默认先验在合法动作间均匀，可切换为先均匀选可动棋子、再均匀选落点。联合训练同时学习布阵；教师模仿是单独的实验入口。[构建、联合训练与评测](two-dark-handoff.md) · [教师预训练](two-dark-warm-start.md)


## 观测与权重兼容性

| 接口 | 双人实现 |
| --- | --- |
| CPU 裁判 | `junqi.judge.two_dark.Environment` 保管真实状态。CPU 观测、候选集和特征平面由原生 `observation.cpp` 生成。 |
| CUDA 采样 | `CudaBatch(layouts, ruleset="two-dark-v1")` 使用双席拓扑和局面状态。两种玩法共用合法落点枚举、公开历史编码、按起格排序的动作输出和设备张量接口。双人后端额外保存库存与重复局面，支持按索引重置已结束的对局。 |
| 手动棋谱 | `utils/two_dark_page/human_adapter.py` 用实际录入的战果、移动和亮旗事件编码本席输入。它沿用原适配器的零坐标及较宽的未知候选。CPU、CUDA 与手动棋谱分别保留已有的信息粒度。 |
| 行棋权重 | `AtaraxosMoveNet(ruleset="two-dark-v1")` 使用 60 格位置表、两席存活和先手特征，局面时钟以 1000 和 200 归一化。四暗使用 129 格和四席特征。两种玩法各自保留价值投影名称与输入列顺序。旧双人类名 `AtaraxosTwoMoveNet` 转入同一实现。 |
| 旧权重的坐标 | 加载标记为 `observation_version="two-dark-v12-runtime"` 的权重时，网络将两列原始坐标按旧裁判的约定置零。归一化后两列均为 −1；同场的其他模型仍按各自的输入约定读取棋盘。 |
| 布阵与教师 | 两种玩法共用因果布阵网络。双人布阵的可行前缀、库存、槽位和教师使用的战果表由双人裁判给出，教师权重和评分在 `heuristics.py` 中维护。 |

## 训练入口

`move_train --ruleset two-dark-v1` 使用设备驻留的分段 PPO。教师模仿增加 `imitate` 子命令。`setup_train --ruleset two-dark-v1` 固定行棋策略学习布阵，`joint_train` 在同一批轨迹上更新两者。联合断点还保存布阵回放，恢复时重新生成在途对局。

`arena --ruleset two-dark-v1` 支持随机对手与冻结权重换边；增加 `heuristic` 子命令可评估教师。评测可选择原始权重或 EMA，手动页面读取原始权重。可执行命令见[训练与构建](two-dark-handoff.md)与[模仿及热启动](two-dark-warm-start.md)。
