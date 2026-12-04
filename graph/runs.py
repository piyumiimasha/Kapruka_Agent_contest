"""
Tracks in-flight message runs so the user can press "Stop".

Stopping = cancelling the asyncio task that runs graph.ainvoke(). This is NOT
LangGraph's interrupt(): interrupt() is a pause a node asks for on purpose;
cancellation is an external abort of the whole run.

A checkout resume consumes a saved interrupt. It runs to its next checkpoint so
Stop cannot rewind a partially applied answer.

In-memory and single-process. With several uvicorn workers a shared channel
(e.g. Redis pub/sub) would be needed to reach the worker that owns the run.
"""
import asyncio

_RUNNING: dict[str, asyncio.Task] = {}
_PROTECTED: set[str] = set()


def is_running(thread_id: str) -> bool:
    return thread_id in _RUNNING


def register(thread_id: str, task: asyncio.Task, *, protected: bool = False) -> None:
    _RUNNING[thread_id] = task
    if protected:
        _PROTECTED.add(thread_id)


def unregister(thread_id: str, task: asyncio.Task) -> None:
    if _RUNNING.get(thread_id) is task:
        del _RUNNING[thread_id]
        _PROTECTED.discard(thread_id)


def request_stop(thread_id: str) -> str:
    """'stopped' | 'protected' | 'not_running'."""
    task = _RUNNING.get(thread_id)
    if not task or task.done():
        return "not_running"
    if thread_id in _PROTECTED:
        return "protected"
    task.cancel()
    return "stopped"
