"""Tests for backend.memory_store."""

from __future__ import annotations

import pytest

from backend.memory_store import append_memory, read_memory, update_section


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


def test_update_section_replaces_one_section_and_keeps_the_others(tmp_path):
    memory_file = tmp_path / "user_habits.md"
    memory_file.write_text(
        "# 用户习惯\n\n## 默认时长\n\n- 写周报 1 小时\n\n## 作息边界\n\n- 午休 12:30\n\n## 联系人\n",
        encoding="utf-8",
    )

    update_section(memory_file, "默认时长", "- 写周报 30 分钟")

    content = read_memory(memory_file)
    assert "- 写周报 1 小时" not in content
    assert "- 写周报 30 分钟" in content
    assert "- 午休 12:30" in content
    assert "## 联系人" in content


def test_update_section_second_write_does_not_keep_the_old_line(tmp_path):
    memory_file = tmp_path / "user_habits.md"
    memory_file.write_text("# 用户习惯\n\n## 默认时长\n\n## 作息边界\n\n## 联系人\n", encoding="utf-8")

    update_section(memory_file, "默认时长", "- 写周报 1 小时")
    update_section(memory_file, "默认时长", "- 写周报 30 分钟")

    content = read_memory(memory_file)
    assert content.count("写周报") == 1
    assert "- 写周报 30 分钟" in content


def test_update_section_adds_a_missing_heading_at_the_end(tmp_path):
    memory_file = tmp_path / "user_habits.md"
    memory_file.write_text("# 用户习惯\n\n## 默认时长\n", encoding="utf-8")

    update_section(memory_file, "联系人", "- 老王是直属领导")

    content = read_memory(memory_file)
    assert content.index("## 默认时长") < content.index("## 联系人")
    assert content.endswith("- 老王是直属领导\n")


def test_update_section_rejects_a_blank_heading(tmp_path):
    memory_file = tmp_path / "user_habits.md"
    memory_file.write_text("# 用户习惯\n", encoding="utf-8")

    with pytest.raises(ValueError):
        update_section(memory_file, "  ", "- 一条")
