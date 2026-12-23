"""Versioned policy settings and compatibility with earlier run snapshots."""
import json
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
    version: Literal[3] = 3
    gating: bool = True
    soft_updates: bool = True
    decay: bool = True
    adaptive_decay: bool = True
    importance_sensitivity: float = Field(0.5, ge=0)
    initial_importance_weighting: bool = True
    routing: bool = True
    fusion: bool = True
    mode: Literal["auto", "skip", "unit", "piece", "fusion", "timeline"] = "auto"
    candidates: int = Field(5, ge=3, le=5)
    half_life_days: float = Field(30.0, gt=0)
    archive_threshold: float = Field(0.1, ge=0)
    min_cosine: float = Field(0.25, ge=-1, le=1)
    min_bm25: float = Field(1.0, ge=0)
    seed_count: int = Field(5, gt=0)
    link_discount: float = Field(0.5, gt=0, le=1)
    timeline_share: float = Field(0.3, ge=0, le=1)
    gate_rrf_k: int = Field(60, gt=0)
    retrieval_rrf_k: int = Field(60, gt=0)
    window_tokens: int = Field(1000, ge=0)
    budget: int = Field(4000, gt=0)

    @model_validator(mode="after")
    def validate_policy(self):
        if self.window_tokens >= int(0.95 * self.budget):
            raise ValueError("Window leaves no room for the prompt after the safety margin")
        if self.mode == "fusion" and not self.fusion:
            raise ValueError("Cannot force disabled fusion")
        if self.adaptive_decay:
            # Importance ranges from 1 to 5. Both extreme half-lives must be usable.
            try:
                span = 2.0 ** (2 * self.importance_sensitivity)
            except OverflowError as exc:
                raise ValueError("Half-life multiplier overflow") from exc
            if not isfinite(self.half_life_days * span) or self.half_life_days / span == 0:
                raise ValueError("Effective half-lives must be finite and positive")
        return self

    @classmethod
    def from_snapshot(cls, run_dir: Path):
        """Read pinned runs without rewriting their original configuration."""
        values = json.loads((run_dir / "memory-config.json").read_text())
        if values.get("version") == 1:
            k = values.pop("rrf_k")
            values.update(version=2, gate_rrf_k=k, retrieval_rrf_k=k)
            values.setdefault("seed_count", 10)
        if values.get("version") == 2:
            values.update(version=3, adaptive_decay=False, initial_importance_weighting=True)
        return cls.model_validate(values)

    def snapshot(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "memory-config.json"
        if path.exists():
            if self.from_snapshot(run_dir) != self:
                raise ValueError("Run directory belongs to a different configuration")
        else:
            path.write_text(self.model_dump_json(indent=2) + "\n")
