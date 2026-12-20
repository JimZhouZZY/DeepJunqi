# Agent 开发入口

修改本仓库前，先阅读 [代码哲学与开发约定](docs/PHILOSOPHY.md)，并查看 [README 的项目架构](README.md#项目架构)。

**绝对不要把模型参数提交到 git。** 权重与检查点（`*.pt`、`*.pth`、`*.safetensors`、`*.ckpt`、`*.onnx`、`*.npz` 等）以及 `runs/`、`artifacts/` 下的训练产物只留在本地或训练机上。不要用 `git add -f` 绕过 `.gitignore`，也不要把权重改名、打包或编码后夹带进提交。提交前用 `git status` 和 `git diff --cached --stat` 确认暂存区里没有这类文件。

涉及四暗信念训练、选权重或搜索评测时，先读 [信念实验记录](docs/four-dark-belief.md)。验证 NLL 衡量真实前缀下的预测质量，不能单独用来判断搜索棋力。

开发约定统一维护在 `docs/PHILOSOPHY.md`，本文件仅提供入口。实施时核对当前源码与调用关系；完成后说明实际改动、验证结果及兼容性或性能影响。
