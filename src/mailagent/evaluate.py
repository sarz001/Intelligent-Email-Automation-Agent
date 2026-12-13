"""Evaluation, same metrics as v1:

* weighted F1 of the 3-way classification,
* end-to-end task success: right class AND the follow-up is correct
  (deadline: exact task + deadline; question: reply cosine similarity > 0.75 to a
  reference reply; other: just the right class),
* average semantic similarity of drafted replies.

Test file: JSONL lines like
{"text": "...", "received": "2025-09-18 10:00", "ground_truth": {"classification": "deadline",
 "task": "...", "deadline": "2025-09-19T17:00:00", "golden_reply": "..."}}
"""
import json
from datetime import datetime

from . import llm as model_ops


def evaluate(llm, path: str, similarity_threshold: float = 0.75) -> dict:
    from sentence_transformers import SentenceTransformer, util
    from sklearn.metrics import f1_score

    sim_model = SentenceTransformer("all-MiniLM-L6-v2")
    items = [json.loads(l) for l in open(path) if l.strip()]
    y_true, y_pred, sims, success = [], [], [], 0

    for it in items:
        gt = it["ground_truth"]
        pred = model_ops.classify(llm, it["text"])
        y_true.append(gt["classification"])
        y_pred.append(pred)
        correct = pred == gt["classification"]

        if gt["classification"] == "deadline":
            received = it.get("received", datetime.now().strftime("%Y-%m-%d %H:%M"))
            data = model_ops.extract(llm, it["text"], received)
            if correct and data and data.get("task") == gt.get("task") and data.get("deadline") == gt.get("deadline"):
                success += 1
        elif gt["classification"] == "question":
            reply = model_ops.draft_reply(llm, it["text"], [])
            if reply and gt.get("golden_reply"):
                s = util.cos_sim(sim_model.encode(reply, convert_to_tensor=True),
                                 sim_model.encode(gt["golden_reply"], convert_to_tensor=True)).item()
                sims.append(s)
                if correct and s > similarity_threshold:
                    success += 1
        elif correct:
            success += 1

    return {
        "n": len(items),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 3),
        "task_success": round(success / len(items), 3) if items else 0.0,
        "avg_reply_similarity": round(sum(sims) / len(sims), 3) if sims else None,
    }
