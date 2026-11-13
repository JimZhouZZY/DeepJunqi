"""Known QQ byte encoding, legality, and mirror-safe pool sampling."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from junqi import LAYOUT_SIZE, RULESET, SEATS, Kind, deployment_mask, judge
from junqi.human_layouts import FORMAT, HumanLayoutPolicy, decode_jql, import_layouts


_HEADER = b"QQGame JQL File\0W\x04\0\0"
_GRID = bytes.fromhex("07 0d 05 0d 06 04 00 09 00 07 0a 08 00 08 04 "
                      "0b 00 09 00 0a 0c 03 0b 0d 0c 03 02 03 0c 0b")


class HumanLayoutTests(unittest.TestCase):
    def test_known_qq_bytes_decode_in_engine_slot_order(self):
        layout = decode_jql(_HEADER + _GRID)
        self.assertEqual(len(layout), LAYOUT_SIZE)
        self.assertEqual(layout[0], Kind.DIVISION)
        self.assertEqual(layout[1], Kind.ENGINEER)
        self.assertEqual(layout[2], Kind.MARSHAL)
        self.assertEqual(layout[5], Kind.BOMB)
        self.assertEqual(layout[20], Kind.MINE)
        self.assertEqual(layout[21], Kind.FLAG)
        self.assertEqual(deployment_mask(0, layout), 0)

        with self.assertRaises(ValueError):
            decode_jql(_HEADER + _GRID[:-1])
        illegal = bytearray(_GRID)
        illegal[0], illegal[5] = illegal[5], illegal[0]
        with self.assertRaises(ValueError):
            decode_jql(_HEADER + illegal)

    def test_tagged_only_default_and_mirror_grouped_split(self):
        mirror = np.frombuffer(_GRID, dtype=np.uint8).reshape(6, 5)[:, ::-1].tobytes()
        other = bytearray(_GRID)
        other[0], other[1] = other[1], other[0]
        unlabelled = bytearray(_GRID)
        unlabelled[0], unlabelled[2] = unlabelled[2], unlabelled[0]
        with TemporaryDirectory() as temp:
            source = Path(temp)
            tagged = source / "非双控" / "双明四暗专用"
            tagged.mkdir(parents=True)
            for name, grid in (("layout", _GRID), ("duplicate", _GRID), ("mirror", mirror),
                               ("other", other), ("invalid", b"")):
                (tagged / f"{name}.jql").write_bytes(_HEADER + grid)
            for mode in ("名人布局", "全明", "双控", "双明专用"):
                folder = source / mode
                folder.mkdir()
                (folder / "layout.jql").write_bytes(_HEADER + unlabelled)
            train, holdout, stats = import_layouts(source, seed=19)
            train2, holdout2, _ = import_layouts(source, seed=19)
            _, _, broader = import_layouts(source, seed=19, include_unlabelled=True)
        self.assertEqual((train, holdout), (train2, holdout2))
        self.assertTrue(set(train).isdisjoint(holdout))
        self.assertEqual(stats["invalid_jql"], 1)
        self.assertEqual(stats["valid_other_mode"], 3)
        self.assertEqual(stats["selected_files"], 4)
        self.assertEqual(stats["unique_layouts"], 3)
        self.assertEqual(stats["unique_mirror_families"], 2)
        self.assertEqual(stats["train_layouts"] + stats["holdout_layouts"], 3)
        original, reflected = (decode_jql(_HEADER + grid) for grid in (_GRID, mirror))
        self.assertIn(original, train + holdout)
        self.assertIn(reflected, train + holdout)
        self.assertEqual(original in train, reflected in train)
        self.assertEqual(broader["unique_mirror_families"], 3)

    def test_policy_round_trip_and_legal_at_each_seat(self):
        original = list(decode_jql(_HEADER + _GRID))
        data = {"format": FORMAT, "ruleset": RULESET, "layouts": [original, original]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "human.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            policy = HumanLayoutPolicy.load(path)
        self.assertEqual(len(policy.layouts), 1)
        self.assertEqual(policy.sample(np.random.default_rng(1)).shape, (LAYOUT_SIZE,))
        self.assertEqual(policy.sample(np.random.default_rng(1), 0).shape, (0, LAYOUT_SIZE))
        layouts = policy.sample_layouts(np.random.default_rng(19), 4)
        np.testing.assert_array_equal(layouts, policy.sample_layouts(np.random.default_rng(19), 4))
        self.assertEqual(layouts.shape, (4, SEATS, LAYOUT_SIZE))
        self.assertEqual(set(map(bytes, layouts.reshape(-1, LAYOUT_SIZE))), {bytes(original)})
        for position in layouts:
            judge.game_from_layouts(position)

        mirror = np.frombuffer(_GRID, dtype=np.uint8).reshape(6, 5)[:, ::-1].tobytes()
        reflected = decode_jql(_HEADER + mirror)
        policy = HumanLayoutPolicy([original, list(reflected)])
        samples = policy.sample(np.random.default_rng(19), 64)
        self.assertEqual(set(map(bytes, samples)), {bytes(original), reflected})
        with self.assertRaises(ValueError):
            HumanLayoutPolicy.from_data({**data, "format": "junqi-human-layouts-v1"})


if __name__ == "__main__":
    unittest.main()
