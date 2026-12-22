"""Fixed-mode FlexA-Mem adapter for paired LoCoMo replays."""
from flexamem.interface import MemoryMethod, Query
from flexamem.methods.flow import FLOW_VARIANTS, ZOOM, FlowMethod
from flexamem.methods.hybrid import TimelinePieces
from flexamem.render.renderer import Rendered
from flexamem.types import Unit


class Baseline(MemoryMethod):
    """Write once and render independent questions against a shared note store."""

    def __init__(self, mode: str, store=None):
        if mode not in ("unit", "piece"):
            raise ValueError(mode)
        self.name = mode
        self.writer = FlowMethod(store, evolve=False)
        self.store = self.writer.store

    def write(self, units: list[Unit]) -> None:
        self.writer.write(units)

    def render(self, query: Query, allowance: int, ref_allowance: int | None = None) -> Rendered:
        # Like the upstream benchmark, reset the timeline for each independent QA.
        settings = FLOW_VARIANTS["flow_s30_ld50"]
        if self.name == "unit":
            method = FlowMethod(self.store, evolve=False, **settings, **ZOOM)
        else:
            method = TimelinePieces(self.store, split=settings["split"])
        return method.render(query, allowance, ref_allowance)
