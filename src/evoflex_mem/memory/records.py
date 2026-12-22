"""Source turns and the writer output, independent of the storage backend."""
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Turn:
    source_id: str
    role: str
    text: str

    def __post_init__(self):
        if not self.source_id or not self.role or not self.text.strip():
            raise ValueError("A turn needs a source ID, role and text")

    @property
    def line(self):
        return f"{self.role}: {self.text}"


@dataclass(frozen=True)
class Chunk:
    session: str
    turns: tuple[Turn, ...]
    timestamp: str = ""

    @property
    def raw(self):
        return "\n".join(t.line for t in self.turns)


class Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    short: str = Field(min_length=1)
    keywords: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    desc: str = ""
    importance: int = Field(3, strict=True, ge=1, le=5)

    @property
    def metadata(self):
        return (f"{self.short}\n{self.desc}\nkeywords: {', '.join(self.keywords)}"
                f"\ntags: {', '.join(self.tags)}")


def normalized(vector):
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    if v.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite nonzero vector")
    return v / norm


def pooled(text, windows, encode):
    """Mean pool encoder-sized windows, then L2 normalize the result."""
    parts = windows(text)
    vectors = np.asarray(encode(parts), dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(parts) or not parts:
        raise ValueError("Expected one embedding per chunk")
    return normalized(vectors.mean(axis=0))
