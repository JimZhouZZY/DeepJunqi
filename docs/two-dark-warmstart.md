# 双人暗棋 Warm-start 与布局库训练

双人训练分为三个阶段。

1. `junqi.two_dark_warmstart` 使用合法随机布局和 HiddenMac v7 的 GPU 适配教师做模仿学习。
2. `tools/build_two_dark_layout_library.py` 生成带规则集和 SHA-256 的合法布局库。
3. `junqi.two_dark_train` 从 warm-start checkpoint 恢复，在布局库上执行完整终局采样和 PPO。

当前训练入口示例：

```sh
CUDA_VISIBLE_DEVICES="$JUNQI_GPU" \
python -m junqi.two_dark_warmstart \
  --output-dir runs/two-dark-warmstart-hiddenmac-v7 \
  --device cuda --updates 8 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 3 --lr 2e-4

python -m tools.build_two_dark_layout_library \
  --output runs/layout-bank-8192.npz --count 8192

CUDA_VISIBLE_DEVICES="$JUNQI_GPUS" \
python -m torch.distributed.run --standalone --nproc_per_node="$JUNQI_GPU_COUNT" \
  -m junqi.two_dark_train \
  --output-dir runs/two-dark-ppo-layoutbank \
  --warm-start runs/two-dark-warmstart-hiddenmac-v7/latest.pt \
  --layout-library runs/layout-bank-8192.npz \
  --updates 100 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 2 --lr-ceil 1e-4 \
  --clip 0.2 --value-weight 0.5
```

三条命令均在仓库根目录运行。先按 [交接文档](two-dark-release-audit.md) 安装 Python 包和构建 CUDA 库，并将 `JUNQI_GPU`、`JUNQI_GPUS` 和 `JUNQI_GPU_COUNT` 设为获分配的设备及其数量。

布局库格式是 `[N, 2, 25] uint8`，其中每一行是已经通过 `two-dark-v1` 引擎验证的双方紧凑棋子布局。正式训练通过 `--layout-library` 均匀采样布局。省略该参数时仍然使用合法随机布局。

正式训练使用完整的 1000 ply 引擎上限，采集旧策略 log-prob，按终局结果构造优势，并执行 PPO clipping、价值损失、熵正则和梯度裁剪。
