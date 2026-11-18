"""HTTP Range (RFC 7233) file streaming so browsers can scrub ``.mp4`` files."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from fastapi import HTTPException
from starlette.responses import Response, StreamingResponse

CHUNK = 1024 * 1024
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """Return inclusive ``(start, end)`` for the first range, ``None`` if malformed.

    Raises 416 when the range cannot be satisfied.
    """
    m = _RANGE.match(header.strip().split(",")[0].strip())
    if m is None or (m.group(1) == "" and m.group(2) == ""):
        return None
    first, last = m.groups()
    if first == "":  # suffix: last N bytes
        n = int(last)
        if n == 0 or size == 0:
            raise _unsatisfiable(size)
        return max(size - n, 0), size - 1
    start = int(first)
    end = size - 1 if last == "" else min(int(last), size - 1)
    if start >= size or end < start:
        raise _unsatisfiable(size)
    return start, end


def _unsatisfiable(size: int) -> HTTPException:
    return HTTPException(
        status_code=416,
        detail="Requested range not satisfiable",
        headers={"Content-Range": f"bytes */{size}"},
    )


def _iter_file(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as f:
        f.seek(start)
        while remaining > 0:
            data = f.read(min(CHUNK, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def range_file_response(
    path: Path, range_header: str | None, media_type: str = "video/mp4"
) -> Response:
    size = path.stat().st_size
    base = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    rng = parse_range(range_header, size) if range_header else None
    if rng is None:
        return StreamingResponse(
            _iter_file(path, 0, size - 1),
            media_type=media_type,
            headers={**base, "Content-Length": str(size)},
        )
    start, end = rng
    return StreamingResponse(
        _iter_file(path, start, end),
        status_code=206,
        media_type=media_type,
        headers={
            **base,
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Content-Length": str(end - start + 1),
        },
    )
