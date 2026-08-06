from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"


class ShutdownRequested(Exception):
    """Raised inside _process_job when the runner should stop gracefully."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        super().__init__(f"Shutdown requested during job {job_id}")


class JobPayload(BaseModel):
    job_id: str
    source_path: Path
    output_dir: Path
    engine: str
    voice: str
    speed: float
    use_gpu: bool
    concat: bool = True
    use_deepspeed: bool = False
    low_vram: bool = False
