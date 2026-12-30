from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass
class JobResult:
    index: int
    value: object = None
    error: dict | None = None


async def bounded_map(function, items, concurrency: int):
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    iterator = iter(enumerate(items))
    pending = set()

    async def execute(index, item):
        try:
            return JobResult(index, await function(item))
        except Exception as exc:
            return JobResult(
                index, error={"type": type(exc).__name__, "message": str(exc)[:1000]}
            )

    def submit():
        entry = next(iterator, None)
        if entry is None:
            return False
        pending.add(asyncio.create_task(execute(*entry)))
        return True

    try:
        for _ in range(concurrency):
            if not submit():
                break
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                result = task.result()
                submit()
                yield result
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
