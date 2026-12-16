"""Static check: web/index.html SSE client must drain stream after terminal event."""
from __future__ import annotations

from pathlib import Path


def process_sse_buffer(buf: str) -> tuple[str, list[str]]:
    rest = buf
    frames: list[str] = []
    while True:
        sep = rest.find("\n\n")
        if sep == -1:
            break
        frame = rest[:sep]
        rest = rest[sep + 2 :]
        if frame.strip():
            frames.append(frame)
    return rest, frames


def test_index_no_early_cancel() -> None:
    html = Path(__file__).resolve().parent.parent.joinpath("web", "index.html").read_text(
        encoding="utf-8"
    )
    assert "reader.cancel" not in html
    assert "streamState.terminalSeen" in html


def test_split_chunk_buffer() -> None:
    chunks = [
        'data: {"type":"text_delta","channel":"thought","step":0,"text":"a"}\n\n',
        'data: {"type":"done","reply":"ok","schedules":[],"memory":"","candidates":null}\n\n',
    ]
    buf = ""
    all_frames: list[str] = []
    for c in chunks:
        buf += c
        buf, frames = process_sse_buffer(buf)
        all_frames.extend(frames)
    assert len(all_frames) == 2

    buf = 'data: {"type":"err'
    assert process_sse_buffer(buf)[1] == []
    buf += 'or"}\n\n'
    _, frames = process_sse_buffer(buf)
    assert len(frames) == 1

    combined = 'data: {"a":1}\n\ndata: {"b":2}\n\n'
    _, frames = process_sse_buffer(combined)
    assert len(frames) == 2
