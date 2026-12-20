# 双暗规则与模型接口

## 对局与判和

`two-dark-v1` 采用 12 行 5 列棋盘，红黑两席各布置 25 枚棋子。走法编号为 `起格 × 60 + 终格`。夺旗或使对方无合法动作获胜。CPU 裁判先结算胜负，仍未结束时依次检查全局手数、连续无交战手数和重复局面。每手为任一方的一次落子。

| 使用场景 | 全局上限 | 连续无交战 | 重复限制 |
| --- | ---: | ---: | --- |
| 原生 CPU 裁判默认值 | 1,000 手 | 200 手 | 同一局面第三次出现判和 |
| 联合训练默认值 | 1,000 手 | 100 手 | 禁止同一枚棋子在两格往返的第四手 |
| [v12 联赛（CSV）](assets/two-dark-elo.csv) | 1,000 手 | 100 手 | 两格往返限制 |

两格往返限制会改变合法动作集合。比较权重时还要核对评测采用的规则。参见[联合训练参数](two-dark-training.md#联合训练)、[四暗规则](four-dark-rules.md)。

## 裁判接口

`junqi_two_dark` 提供 CPU 裁判，`perfect_state()` 和 `load_board_state()` 供可信的重放与测试使用。本席通过 `observation(player)` 获得可见棋面，通过 `piece_support(player)` 取得身份候选。双人 CUDA 批量后端输出本席朝向的 `cells`、`history`、`global`、`piece_support`，以及填充后的合法动作和有效数量。CPU 的 14 通道特征平面与 GPU 行棋网络输入各有自己的格式。

```python
from junqi.judge import two_dark

game = two_dark.Environment()
game.reset_random()
board = game.observation(two_dark.RED)
actions = game.legal_actions(two_dark.RED)
```

## 观测与权重兼容性

| 接口 | 双人实现 |
| --- | --- |
| CPU 裁判 | `junqi.judge.two_dark.Environment` 保管真实状态。CPU 观测、候选集和特征平面由原生 `observation.cpp` 生成。 |
| CUDA 采样 | `CudaBatch(layouts, ruleset="two-dark-v1")` 使用双席拓扑和局面状态。两种玩法共用合法落点枚举、公开历史编码、按起格排序的动作输出和设备张量接口。双人后端额外保存库存与重复局面，支持按索引重置已结束的对局。 |
| 手动棋谱 | `utils/web_session.py` 用实际录入的战果、移动和亮旗事件编码本席输入。它沿用原适配器的零坐标及较宽的未知候选。CPU、CUDA 与手动棋谱分别保留已有的信息粒度。 |
| 行棋权重 | `AtaraxosMoveNet(ruleset="two-dark-v1")` 使用 60 格位置表、两席存活和先手特征，局面时钟以 1000 和 200 归一化。四暗使用 129 格和四席特征。两种玩法各自保留价值投影名称与输入列顺序。旧双人类名 `AtaraxosTwoMoveNet` 转入同一实现。 |
| 行棋输入的坐标 | 网络读取观测的两列坐标，按 `(坐标 - 8) / 8` 归一化。手动棋谱适配器提供两列零，归一化后均为 −1。 |
| 布阵与教师 | 两种玩法共用因果布阵网络。双人布阵的可行前缀、库存、槽位和教师使用的战果表由双人裁判给出，教师权重和评分在 `heuristics.py` 中维护。 |

行棋网络使用格点 token、注意力层和合法走法的 query/key 打分，价值头预测负、和、胜。训练方法与旧权重迁移见[双暗训练](two-dark-training.md)，实战录入见[工作台](workbench.md#双暗手动录入)。
