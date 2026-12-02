"""冻结既有网络与权重文件契约，并验证共享文件写入的失败原子性。"""

import hashlib
import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from junqi import Batch
from junqi.agent import CheckpointPolicy, pad_legal, tensor_observation
from junqi.checkpoint import atomic_write, read_checkpoint, write_json
from junqi.networks import AtaraxosMoveNet, AtaraxosSetupNet, PolicyValueNet


def fingerprint(value):
  return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class CompatibilityTests(unittest.TestCase):
  def test_random_tools_do_not_load_networks_or_training(self):
    # 基础对弈只需要 NumPy 与原生裁判，导入工具不会顺带加载训练框架。
    code = """
import sys
from junqi.agent import make_policy
from utils.web import Workbench
app = Workbench([('random', '随机策略', None)])
state = app.create({'mode': 'watch', 'seat': 0,
                    'north_south': 'random', 'east_west': 'random'})
assert state['ply'] == 0
assert make_policy('random').name == 'random'
assert not {'torch', 'junqi.networks', 'junqi.move_train', 'junqi.setup_train'} & sys.modules.keys()
"""
    result = subprocess.run(
      [sys.executable, "-c", code],
      capture_output=True,
      text=True,
      env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
      timeout=20,
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

  def test_existing_network_contracts(self):
    # 基准由重构前的三个默认网络导出，独立固定参数结构与注册顺序。
    path = Path(__file__).with_name("fixtures") / "network-contract.json"
    expected = json.loads(path.read_text(encoding="utf-8"))
    for cls in (PolicyValueNet, AtaraxosMoveNet, AtaraxosSetupNet):
      with self.subTest(network=cls.__name__):
        # 既有 Ataraxos 权重通过显式配置保留 32 步的参数形状。
        model = cls(history_length=32) if cls is AtaraxosMoveNet else cls()
        schema = [
          (key, list(value.shape), str(value.dtype)) for key, value in model.state_dict().items()
        ]
        contract = expected[cls.__name__]
        self.assertEqual(sum(p.numel() for p in model.parameters()), contract["parameters"])
        self.assertEqual(fingerprint(schema), contract["state_schema"])
        self.assertEqual(
          fingerprint([name for name, _ in model.named_parameters()]),
          contract["parameter_order"],
        )
        for method, signature in contract["signatures"].items():
          self.assertEqual(str(inspect.signature(getattr(cls, method))), signature)

  def test_legacy_graph_weights_load_with_unchanged_outputs(self):
    torch.manual_seed(83)
    model = PolicyValueNet(width=16, history_length=4).eval()
    batch = Batch(2, seed=89)
    obs = batch.observe(history_limit=4, canonical=True)
    ids, offsets = batch.legal_actions(canonical=True)
    with torch.inference_mode():
      logits, value = model(
        tensor_observation(obs, "cpu"), torch.from_numpy(pad_legal(ids, offsets))
      )

    with TemporaryDirectory() as directory:
      path = Path(directory) / "legacy.pt"
      # 早期推理权重没有版本、规则和优化器字段，仍按原网络配置严格载入。
      torch.save(
        {"model_config": {"width": 16, "history_length": 4}, "model": model.state_dict()},
        path,
      )
      loaded = CheckpointPolicy(path, "cpu")
      _, restored_logits, restored_value = loaded.predict(obs, ids, offsets)
      np.testing.assert_array_equal(restored_logits, logits.numpy())
      np.testing.assert_array_equal(restored_value, value.numpy())
      with self.assertRaisesRegex(ValueError, "incompatible"):
        read_checkpoint(path)

  def test_failed_write_preserves_previous_file_and_removes_temporary(self):
    with TemporaryDirectory() as directory:
      path = Path(directory) / "report.json"
      write_json(path, {"完成": 1}, ensure_ascii=False)
      original = path.read_bytes()

      def fail(handle):
        handle.write("partial")
        raise OSError("interrupted")

      with self.assertRaisesRegex(OSError, "interrupted"):
        atomic_write(path, fail)
      self.assertEqual(path.read_bytes(), original)
      self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
  unittest.main()
