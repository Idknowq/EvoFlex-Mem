"""Versioned policy settings. Later phases implement the decision policies."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    version: Literal[1] = 1
    gating: bool = True
    soft_updates: bool = True
    decay: bool = True
    routing: bool = True
    fusion: bool = True
    mode: Literal["auto", "skip", "unit", "piece", "fusion", "timeline"] = "auto"
    candidates: int = Field(5, ge=3, le=5)
    half_life_days: float = Field(90.0, gt=0)
    archive_threshold: float = Field(0.05, ge=0)
    min_cosine: float = Field(0.0, ge=-1, le=1)
    min_bm25: float = Field(0.0, ge=0)
    seed_count: int = Field(10, gt=0)
    link_discount: float = Field(0.5, gt=0, le=1)
    timeline_share: float = Field(0.3, ge=0, le=1)
    rrf_k: int = Field(60, gt=0)
    window_tokens: int = Field(1000, ge=0)
    budget: int = Field(4000, gt=0)

    @model_validator(mode="after")
    def valid_budget(self):
        if self.window_tokens >= int(0.95 * self.budget):
            raise ValueError("Window leaves no room for the prompt after the safety margin")
        if self.mode == "fusion" and not self.fusion:
            raise ValueError("Cannot force disabled fusion")
        return self

    def snapshot(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "memory-config.json"
        if path.exists():
            if self.model_validate_json(path.read_text()) != self:
                raise ValueError("Run directory belongs to a different configuration")
        else:
            path.write_text(self.model_dump_json(indent=2) + "\n")
