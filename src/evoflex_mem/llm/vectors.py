"""MiniLM compatibility with the pinned FlexA-Mem model and cost ledger."""
from evoflex_mem.memory.records import pooled


def metadata_vector(text):
    from flexamem.llm.embed import embed_one

    return embed_one(text)


def raw_vector(text):
    from flexamem.llm import embed

    def windows(source):
        parts = embed.windows(source)
        tokenizer = embed._model().tokenizer
        for part in parts:
            if len(tokenizer(part, truncation=False, verbose=False)["input_ids"]) > embed.WINDOW:
                raise ValueError("Raw window exceeds encoder capacity")
        return parts

    return pooled(text, windows, embed.embed)
