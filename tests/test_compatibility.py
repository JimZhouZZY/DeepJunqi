"""冻结既有网络与权重文件契约，并验证共享文件写入的失败原子性。"""

import hashlib
import inspect
import json
import os
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from junqi import RULESET, Batch, agent, arena, judge, move_train, setup_train
from junqi.agent import CheckpointPolicy, load_move_weights, pad_legal, tensor_observation
from junqi.checkpoint import atomic_write, read_checkpoint, write_json
from junqi.networks import AtaraxosMoveNet, AtaraxosSetupNet, AtaraxosTwoMoveNet, PolicyValueNet
from utils import elo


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
          actual = inspect.signature(getattr(cls, method))
          if cls is AtaraxosMoveNet and method == "__init__":
            # 可选规则和跳过策略不改变旧网络的参数契约。
            options = {"ruleset": RULESET, "use_pass_policy": False}
            for name, default in options.items():
              parameter = actual.parameters[name]
              self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
              self.assertEqual(parameter.default, default)
            actual = actual.replace(
              parameters=[p for p in actual.parameters.values() if p.name not in options]
            )
          self.assertEqual(str(actual), signature)

  def test_two_dark_checkpoint_schema_and_ema_selection(self):
    config = dict(width=16, depth=2, heads=4, history_length=4)
    model = AtaraxosMoveNet(ruleset=judge.two_dark.RULESET, **config)
    raw = model.state_dict()
    schema = [(key, list(x.shape), str(x.dtype)) for key, x in raw.items()]
    self.assertEqual(
      fingerprint(schema), "79fa4cbea0d506a2909d52d3b3ccd9e3cc4b48916376019dd340c42353187cd3"
    )
    AtaraxosTwoMoveNet(**config).load_state_dict(raw, strict=True)
    saved = dict(config=dict(width=16, depth=2, heads=4, history_limit=4), model=raw)
    ema = dict(raw, **{"outcome.bias": raw["outcome.bias"] + 1})
    for weights, prefer_ema, key in (
      (saved, True, "model"),
      (dict(saved, ema_model=ema), False, "model"),
      (dict(saved, ema_model=ema), True, "ema_model"),
    ):
      restored, selected = load_move_weights(
        weights, "cpu", ruleset=judge.two_dark.RULESET, use_ema=prefer_ema
      )
      self.assertEqual(selected, key)
      torch.testing.assert_close(
        restored.outcome.bias, weights[key]["outcome.bias"], rtol=0, atol=0
      )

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


@pytest.mark.parametrize(
  ("module", "four_option", "two_option"),
  [
    (move_train, "--greedy-fraction", "--train-every-per-player"),
    (setup_train, "--pairs", "--layout-bank"),
    (arena, "--candidate", "--reference-checkpoint"),
  ],
)
@pytest.mark.parametrize("ruleset", [None, "four-dark-v1", "two-dark-v1"])
def test_shared_cli_selects_the_ruleset(module, four_option, two_option, ruleset, capsys):
  argv = ["--help"]
  if ruleset:
    argv.extend(["--ruleset", ruleset])
  with pytest.raises(SystemExit) as result:
    module.main(argv)
  assert result.value.code == 0
  help_text = capsys.readouterr().out
  assert (four_option in help_text) == (ruleset != "two-dark-v1")
  assert (two_option in help_text) == (ruleset == "two-dark-v1")


@pytest.mark.parametrize(
  ("module", "args"),
  [
    (move_train, ["--output-dir", "run"]),
    (setup_train, ["--output", "setup.pt"]),
    (arena, ["--candidate", "random"]),
    (elo, ["--models", "a.pt", "b.pt", "--output", "ratings"]),
  ],
)
@pytest.mark.parametrize(
  "invalid",
  [
    ["--rule", "two-dark-v1"],
    ["--r=two-dark-v1"],
    ["--rulset=two-dark-v1"],
    ["--rulesets", "four-dark-v1"],
    ["--ruleset", "two-drak-v1"],
    ["--ruleset=Four-dark-v1"],
    ["--ruleset="],
    ["--ruleset"],
  ],
)
def test_shared_cli_rejects_misspelled_ruleset(
  module, args, invalid, capsys, tmp_path, monkeypatch
):
  monkeypatch.chdir(tmp_path)
  with pytest.raises(SystemExit) as error:
    module.main([*args, *invalid])
  assert error.value.code == 2
  assert invalid[0].split("=")[0] in capsys.readouterr().err
  assert not list(tmp_path.iterdir())


def test_unknown_ruleset_fails_before_checkpoint_io_or_tournament_setup(monkeypatch):
  def unexpected_read(*args, **kwargs):
    pytest.fail("玩法无效时不应读取权重")

  monkeypatch.setattr(agent, "read_checkpoint", unexpected_read)
  monkeypatch.setattr(torch, "load", unexpected_read)
  with pytest.raises(ValueError, match="unknown ruleset"):
    agent.load_move_model("missing.pt", "cpu", ruleset="two-drak-v1")

  with pytest.raises(ValueError, match="unknown ruleset"):
    elo.run(Namespace(ruleset="four-drak-v1"))


@pytest.mark.parametrize("ruleset", [RULESET, judge.two_dark.RULESET])
def test_rejects_misspelled_ruleset_in_checkpoint(ruleset):
  with pytest.raises(ValueError, match="checkpoint ruleset"):
    load_move_weights({"ruleset": "two-drak-v1"}, "cpu", ruleset=ruleset)


@pytest.mark.parametrize(
  ("ruleset", "expected"),
  [
    (
      "two-dark-v1",
      [
        -0.042274341,
        -0.066066921,
        -0.125998899,
        -0.075077668,
        -0.204340458,
        -0.127283782,
        -0.072974093,
        -0.206894338,
      ],
    ),
    (
      "four-dark-v1",
      [
        -0.037955027,
        -0.069465369,
        -0.161216825,
        -0.041154124,
        -0.231028885,
        -0.149769694,
        -0.051385455,
        -0.223805055,
      ],
    ),
  ],
)
def test_legacy_move_network_numerics(ruleset, expected):
  # 固定参数、首末格历史及终局填充，基准值来自 b78d8bb6211a 的两份原始网络。
  cells = judge.geometry(ruleset).cells
  model = AtaraxosMoveNet(ruleset=ruleset, width=16, depth=1, heads=2, history_length=2).eval()
  with torch.no_grad():
    for index, param in enumerate(model.parameters()):
      values = torch.arange(param.numel(), dtype=torch.float32).reshape_as(param)
      param.copy_(0.15 * torch.sin(values * 0.17 + index))
    observation = {
      "cells": torch.zeros(2, cells, 8, dtype=torch.int16),
      "global": torch.tensor(
        [[0, 0, 53, 7, 0, -1, 1, 1, 0, 0, 2, 1], [0, -1, 201, 70, 1, -1, 0, 1, 0, 1, 1, 0]]
      ),
      "history": torch.tensor(
        [
          [[-1] * 10, [0, 0, cells - 1, 2, -1, -1, -1, -1, 0, -1]],
          [[1, cells - 1, 0, 0, -1, -1, -1, -1, 0, -1], [-1] * 10],
        ]
      ),
      "piece_support": torch.arange(cells).expand(2, -1),
    }
    observation["cells"][:, 0, 1:4] = -1
    observation["cells"][:, -1, 1:4] = torch.tensor([1, -1, 8])
    ids = torch.tensor([[cells - 1, cells * (cells - 1), -1], [-1, -1, -1]])
    policy, outcome = model.forward_distribution(observation, ids)
    assert torch.isneginf(policy[0, 2]) and torch.isneginf(policy[1, 1:]).all()
    assert policy[1, 0] == 0
    torch.testing.assert_close(
      torch.cat([policy[0, :2], outcome.flatten()]), torch.tensor(expected), rtol=1e-5, atol=2e-6
    )


if __name__ == "__main__":
  unittest.main()
