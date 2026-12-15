from __future__ import annotations

from pathlib import Path

import pytest

from backend.events import (
    EVENT_TYPES,
    EventError,
    encode_sse,
    parse_sse,
    validate_event,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "replay_events.txt"


def test_replay_fixture_parse():
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    events = parse_sse(raw)
    assert len(events) == 7

    assert events[0]["type"] == "text_delta"
    assert events[0]["channel"] == "thought"
    assert events[0]["step"] == 0
    assert isinstance(events[0]["text"], str)

    assert events[1]["type"] == "text_delta"
    assert events[1]["channel"] == "thought"
    assert events[1]["step"] == 0

    assert events[2]["type"] == "tool_call"
    assert events[2]["name"] == "list_schedules"
    assert events[2]["arguments"] == {
        "start_date": "2026-09-05",
        "end_date": "2026-09-05",
    }
    assert isinstance(events[2]["arguments"], dict)

    assert events[3]["type"] == "observation"
    assert events[3]["name"] == "list_schedules"

    assert events[4]["type"] == "text_delta"
    assert events[4]["channel"] == "reply"
    assert events[4]["text"] == "明天下午"

    assert events[5]["type"] == "text_delta"
    assert events[5]["channel"] == "reply"
    assert events[5]["text"] == "没有安排。"

    assert events[6]["type"] == "done"
    assert events[6]["reply"] == "明天下午没有安排。"
    assert events[6]["schedules"] == [
        {
            "id": 1,
            "user_id": "default",
            "title": "与老王开会",
            "start_time": "2026-09-06T10:00:00",
            "end_time": "2026-09-06T11:00:00",
            "location": "会议室A",
            "participants": ["老王"],
            "flexibility": "rigid",
            "is_deleted": 0,
            "created_at": "2026-09-04T09:00:00",
            "updated_at": "2026-09-04T09:00:00",
        }
    ]
    assert events[6]["memory"] == "# 习惯\n\n## 默认时长\n\n## 作息边界\n\n## 联系人"
    assert events[6]["candidates"] is None

    for ev in events:
        assert ev["type"] in EVENT_TYPES


def test_encode_parse_roundtrip():
    raw = FIXTURE_PATH.read_text(encoding="utf-8")
    events = parse_sse(raw)
    reencoded = "".join(encode_sse(ev) for ev in events)
    again = parse_sse(reencoded)
    assert again == events


def test_validate_rejects_unknown_type():
    with pytest.raises(EventError):
        validate_event({"type": "debug", "message": "x"})


def test_validate_rejects_invalid_text_delta_channel():
    with pytest.raises(EventError):
        validate_event(
            {
                "type": "text_delta",
                "channel": "trace",
                "step": 0,
                "text": "hi",
            }
        )


def test_validate_rejects_tool_call_arguments_string():
    with pytest.raises(EventError):
        validate_event(
            {
                "type": "tool_call",
                "step": 0,
                "name": "list_schedules",
                "arguments": '{"start_date":"2026-09-05"}',
            }
        )