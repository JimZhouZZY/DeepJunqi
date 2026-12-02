# 双人暗棋 Warm-start 与布局库训练

固定布局的教师预训练实验分为三个阶段。联合训练的冷启动入口见[双人分支交接](two-dark-release-audit.md)。

1. `junqi.move_train --ruleset two-dark-v1 imitate` 使用合法随机布局和双人启发式教师做模仿学习。
2. `utils/two_dark_page/build_layout_library.py` 生成带规则集和 SHA-256 的合法布局库。
3. `junqi.move_train --ruleset two-dark-v1` 加载教师预训练得到的行棋权重，重新开始 PPO 计数，在布局库上分段采样。

当前训练入口示例：

```sh
CUDA_VISIBLE_DEVICES="$JUNQI_GPU" \
python -m junqi.move_train --ruleset two-dark-v1 imitate \
  --output-dir runs/two-dark-warmstart \
  --device cuda --updates 8 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 3 --lr 2e-4

python -m utils.two_dark_page.build_layout_library \
  --output runs/layout-bank-8192.npz --count 8192

CUDA_VISIBLE_DEVICES="$JUNQI_GPUS" \
python -m torch.distributed.run --standalone --nproc_per_node="$JUNQI_GPU_COUNT" \
  -m junqi.move_train --ruleset two-dark-v1 \
  --output-dir runs/two-dark-ppo-layoutbank \
  --warm-start runs/two-dark-warmstart/latest.pt \
  --layout-library runs/layout-bank-8192.npz \
  --updates 100 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 2 --lr-ceil 1e-4 \
  --clip 0.2 --value-weight 0.5
```

三条命令均在仓库根目录运行。先按 [交接文档](two-dark-release-audit.md) 安装 Python 包和构建 CUDA 库，并将 `JUNQI_GPU`、`JUNQI_GPUS` 和 `JUNQI_GPU_COUNT` 设为获分配的设备及其数量。

布局库格式是 `[N, 2, 25] uint8`，其中每一行是已经通过 `two-dark-v1` 引擎验证的双方紧凑棋子布局。正式训练通过 `--layout-library` 均匀采样布局。省略该参数时仍然使用合法随机布局。

每个采样片段最多推进 `min(max_plies, 2 × train_every_per_player)` 个半回合，示例默认是 202。对已结束的轨迹使用终局结果，未结束的片段使用价值估计计算回报和优势。1000 半回合是整局上限。
