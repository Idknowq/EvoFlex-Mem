"""Run a small synthetic write sequence with DeepSeek Flash and the upstream ledger."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "Flex-Amem/src")]
os.environ["HF_HUB_OFFLINE"] = "1"

from evoflex_mem.engine import MemoryEngine
from evoflex_mem.memory.records import Turn
from flexamem.llm import client, ledger


class JsonWriter(client.LLM):
    def _request(self, spec, messages, schema, max_tokens=None, *args):
        # Let the gate validate raw output once, without upstream schema retries.
        return super()._request(spec, messages, None, max_tokens, response_format={"type": "json_object"})


CASES = [
    ("I live in Shanghai and I play the violin.", "ADD"),
    ("Thanks! Have a great day!", "NOOP"),
    ("I play the violin and live in Shanghai.", "NOOP"),
    ("I now live in Hangzhou instead of Shanghai.", "UPDATE"),
    ("I moved from Hangzhou to Beijing. Beijing is my current home.", "UPDATE"),
    ("My dog's name is Pepper.", "ADD"),
]


def main():
    out = ROOT / "artifacts/phase3" / uuid4().hex[:12]
    ledger.set_ledger(out / "ledger.jsonl")
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    env = dotenv_values(ROOT / ".env")
    os.environ["DEEPSEEK_API_KEY"] = env["DEEPSEEK_API_KEY"]
    cfg["base_url"] = env["BASE_URL"]
    model = JsonWriter(cfg, cache_path=out / "cache.sqlite")

    def complete(messages):
        return model.call("memory", messages, phase="write", allow_empty=True)

    engine = MemoryEngine(out, complete=complete)
    user = "synthetic"
    results = []
    for i, (text, expected) in enumerate(CASES):
        start = perf_counter()
        with ledger.ledger_context(case=i):
            engine.append(user, "demo", Turn(str(i), "user", text))
            engine.flush(user, "demo")
        row = engine.store.decisions(user)[-1]
        results.append(dict(**row, expected=expected, elapsed_s=perf_counter() - start))
        print(i, expected, row["operation"], flush=True)
    edges = engine.store.edges(user, "evolution")
    expected_edges = [(results[i]["id"], results[j]["id"]) for i, j in [(0, 3), (3, 4)]]
    report = dict(model=cfg["roles"]["memory"], cases=results, evolution=edges,
                  correct_targets=edges == expected_edges,
                  violin_active=bool(engine.store.search(user, "violin", pieces=True)))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out, report["correct_targets"], report["violin_active"])


if __name__ == "__main__":
    main()
