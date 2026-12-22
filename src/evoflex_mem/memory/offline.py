"""Reuse the pinned upstream segmenter while retaining LoCoMo's original turn IDs."""
import re

from evoflex_mem.memory.records import Chunk, Turn


def locomo_chunks(sample):
    from flexamem.bench.locomo.data import _content
    from flexamem.memory.segmenter import lme_units

    conversation = sample["conversation"]
    numbers = sorted(int(k[8:]) for k in conversation if re.fullmatch(r"session_\d+", k))
    for number in numbers:
        key = f"session_{number}"
        turns = [Turn(t["dia_id"], t["speaker"], _content(t).strip()) for t in conversation[key]]
        session = dict(sid=f"s{number}", date=conversation[f"{key}_date_time"],
                       turns=[dict(role=t.role, content=t.text) for t in turns])
        offset = 0
        for unit in lme_units([session], starter=conversation["speaker_a"]):
            end = int(unit.span.rsplit("-", 1)[1])
            chunk = Chunk(f"{sample['sample_id']}/{unit.source}", tuple(turns[offset:end]), unit.time)
            if chunk.raw != unit.text:
                raise ValueError("Upstream segmentation and source turns disagree")
            yield chunk
            offset = end
