"""Shared LoCoMo evaluation scope. Keep upstream IDs for paired comparisons."""

CATEGORIES = (1, 2, 3, 4)


def evaluation_view(conversation):
    questions = [q for q in conversation["questions"] if q["category"] in CATEGORIES]
    return {
        **conversation,
        "questions": questions,
        "guard": tuple(q["question"] for q in questions),
        "gold": {q["qid"]: conversation["gold"][q["qid"]] for q in questions},
    }
