"""Tests for backend.memory_store."""

from __future__ import annotations

from backend.memory_store import append_memory, read_memory


def test_append_memory_preserves_prior_content_and_suffix(tmp_path):
    memory_file = tmp_path / "user_habits.md"
    initial = "# 用户习惯\n\n## 默认时长\n\n## 作息边界\n\n## 联系人\n"
    memory_file.write_text(initial, encoding="utf-8")

    append_text = "\n- 午休 30 分钟\n"
    append_memory(memory_file, append_text)

    content = read_memory(memory_file)
    assert content.startswith(initial)
    assert content.endswith(append_text)
    assert content == initial + append_text