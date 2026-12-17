import tempfile
import unittest
from pathlib import Path

from data_utils.hyworld_poses import load_pose_pool, load_pose_schedule, pose_for_prompt


class HYWorldPosePoolTest(unittest.TestCase):
    def test_single_pose_fallback(self):
        poses = load_pose_pool("w-8")
        self.assertEqual([(item.pose_id, item.value) for item in poses], [("fixed", "w-8")])

    def test_prompt_assignment_is_order_independent_and_seeded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "poses.txt"
            path.write_text("forward\tw-56\nyaw\tleft-56\n", encoding="utf-8")
            poses = load_pose_pool("unused", str(path))
            selected = pose_for_prompt("A forest path", poses, seed=7)
            pose_for_prompt("A different prompt", poses, seed=7)
            self.assertEqual(selected, pose_for_prompt("A forest path", poses, 7))
            self.assertIn(selected, poses)

    def test_schedule_is_read_in_line_order_and_can_take_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schedule.txt"
            path.write_text("first\tw-56\nsecond\ts-56\n", encoding="utf-8")
            schedule = load_pose_schedule(str(path), expected_count=1)
            self.assertEqual([(item.pose_id, item.value) for item in schedule], [("first", "w-56")])

    def test_schedule_allows_repeated_pose_ids_with_same_value(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schedule.txt"
            path.write_text("forward\tw-56\nforward\tw-56\n", encoding="utf-8")
            self.assertEqual(len(load_pose_schedule(str(path), 2)), 2)

    def test_relative_json_pose_is_resolved_from_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pose_json = root / "camera.json"
            pose_json.write_text("{}", encoding="utf-8")
            pool = root / "poses.txt"
            pool.write_text("custom\tcamera.json\n", encoding="utf-8")
            poses = load_pose_pool("unused", str(pool))
            self.assertEqual(poses[0].value, str(pose_json.resolve()))


if __name__ == "__main__":
    unittest.main()
