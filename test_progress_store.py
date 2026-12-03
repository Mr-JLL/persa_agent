import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from progress_store import Progress, load_progress, save_progress


class ProgressStoreTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "progress.md"
        self.original = Progress("了解状态的作用", "旧卡点", "旧停点")
        self.updated = Progress("了解状态的作用\n已跑通第一个示例", "", "尝试加一个分支")

    def test_missing_file_returns_none_without_creating_it(self):
        self.assertIsNone(load_progress(self.path))
        self.assertFalse(self.path.exists())

    def test_first_save_round_trips_multiline_text_and_empty_sections(self):
        save_progress(self.path, self.updated)

        self.assertEqual(load_progress(self.path), self.updated)
        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "## 已想通\n\n了解状态的作用\n已跑通第一个示例\n\n"
            "## 未解决的卡点\n\n## 最后停在哪一步\n\n尝试加一个分支\n",
        )

    def test_windows_line_endings_load(self):
        markdown = "## 已想通\r\n\r\n第一行\r\n第二行\r\n\r\n"
        markdown += "## 未解决的卡点\r\n\r\n## 最后停在哪一步\r\n"
        self.path.write_bytes(markdown.encode("utf-8"))

        self.assertEqual(load_progress(self.path), Progress("第一行\n第二行", "", ""))

    def test_second_save_replaces_the_previous_snapshot(self):
        save_progress(self.path, self.original)
        save_progress(self.path, self.updated)

        self.assertEqual(load_progress(self.path), self.updated)
        markdown = self.path.read_text(encoding="utf-8")
        self.assertNotIn("旧卡点", markdown)
        self.assertNotIn("旧停点", markdown)
        self.assertEqual(
            [line for line in markdown.splitlines() if line.startswith("## ")],
            ["## 已想通", "## 未解决的卡点", "## 最后停在哪一步"],
        )
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_partial_temp_write_leaves_previous_snapshot_intact(self):
        save_progress(self.path, self.original)
        original_bytes = self.path.read_bytes()

        @contextmanager
        def partially_writable_file(**kwargs):
            with NamedTemporaryFile(**kwargs) as file:
                def write_partial_text(markdown):
                    file.write(markdown[: len(markdown) // 2])
                    file.flush()
                    raise OSError("simulated write failure")

                yield SimpleNamespace(name=file.name, write=write_partial_text)

        with patch("progress_store.NamedTemporaryFile", side_effect=partially_writable_file):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                save_progress(self.path, self.updated)

        self.assertEqual(self.path.read_bytes(), original_bytes)
        self.assertEqual(load_progress(self.path), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_replace_failure_leaves_previous_snapshot_intact(self):
        save_progress(self.path, self.original)
        original_bytes = self.path.read_bytes()

        with patch("progress_store.os.replace", side_effect=PermissionError("file locked")):
            with self.assertRaisesRegex(PermissionError, "file locked"):
                save_progress(self.path, self.updated)

        self.assertEqual(self.path.read_bytes(), original_bytes)
        self.assertEqual(load_progress(self.path), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_bad_section_layout_is_reported_and_preserved(self):
        cases = {
            "empty": "",
            "missing": "## 已想通\n## 最后停在哪一步\n",
            "duplicate": "## 已想通\n## 未解决的卡点\n## 已想通\n## 最后停在哪一步\n",
            "out of order": "## 未解决的卡点\n## 已想通\n## 最后停在哪一步\n",
        }
        for name, markdown in cases.items():
            with self.subTest(name=name):
                original_bytes = markdown.encode("utf-8")
                self.path.write_bytes(original_bytes)
                with self.assertRaisesRegex(ValueError, r"progress\.md"):
                    load_progress(self.path)
                with self.assertRaises(ValueError):
                    save_progress(self.path, self.updated)
                self.assertEqual(self.path.read_bytes(), original_bytes)

    def test_reserved_heading_in_new_body_is_rejected_before_save(self):
        save_progress(self.path, self.original)
        invalid_update = Progress("学到的内容\n\n## 未解决的卡点", "", "")

        with self.assertRaises(ValueError):
            save_progress(self.path, invalid_update)

        self.assertEqual(load_progress(self.path), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_fenced_headings_round_trip_as_section_content(self):
        examples = (
            "```markdown\n## 示例标题\n```",
            "~~~~markdown\n## 未解决的卡点\n~~~\n## 最后停在哪一步\n~~~~",
            "```inline code```",
        )
        for example in examples:
            with self.subTest(example=example):
                progress = Progress("了解状态的作用", example, "检查提示词输出")
                save_progress(self.path, progress)
                self.assertEqual(load_progress(self.path), progress)

    def test_invalid_utf8_is_reported_and_preserved(self):
        self.path.write_bytes(b"\xff\xfe")

        with self.assertRaises(UnicodeDecodeError):
            load_progress(self.path)
        with self.assertRaises(UnicodeDecodeError):
            save_progress(self.path, self.updated)

        self.assertEqual(self.path.read_bytes(), b"\xff\xfe")

    def test_read_permission_error_is_not_treated_as_missing(self):
        save_progress(self.path, self.original)

        with patch.object(Path, "read_text", side_effect=PermissionError("access denied")):
            with self.assertRaisesRegex(PermissionError, "access denied"):
                load_progress(self.path)
            with self.assertRaisesRegex(PermissionError, "access denied"):
                save_progress(self.path, self.updated)

        self.assertEqual(load_progress(self.path), self.original)


if __name__ == "__main__":
    unittest.main()
