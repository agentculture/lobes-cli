"""Parity: the checkpoint's own Transformers path vs the vLLM BF16 lane's recorded probabilities.

Runs NemotronForDecision (trust_remote_code, BF16, CPU) through prepare_decisions + decide (the raw
code logits a LoRA trainer would optimise), softmaxes them, maps them to the same keys run_probe.py
writes (choice: option names; noul: true/false; score: "0".."n-1"), and writes run_probe-format rows.

    python parity_hf.py MODEL_DIR probe.jsonl out.jsonl [--layout state_sees_own_question]
"""

import argparse
import json
import time

import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("probe")
ap.add_argument("out")
ap.add_argument("--layout", default=None)
ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)

tok = AutoTokenizer.from_pretrained(a.model)
t0 = time.time()
model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16)
model.eval()
print(f"loaded in {time.time() - t0:.0f}s, attn={model.config._attn_implementation}", flush=True)


def keys_of(q: dict) -> list[str]:
    if q["type"] == "noul":
        return ["false", "true"]  # NemotronForDecision codes false before true
    if q["type"] == "choice":
        return list(q["criteria"])
    return [str(i) for i in range(len(q["criteria"]))]


with open(a.out, "w") as out:
    for line in open(a.probe):
        r = json.loads(line)
        req = {"state": r["record"]["state"], "questions": r["record"]["questions"]}
        t1 = time.perf_counter()
        probs, n_tok = {}, 0
        with torch.no_grad():
            for batch in model.prepare_decisions(
                req, tokenizer=tok, decision_attention_layout=a.layout
            ):
                n_tok += batch.model_inputs["input_ids"].numel()
                scores = model.decide(**batch.model_inputs)
                for score, q in zip(scores, batch.questions):
                    name = q["name"]
                    p = score.float().softmax(-1).tolist()
                    probs[name] = dict(zip(keys_of(r["record"]["questions"][name]), p))
        ms = (time.perf_counter() - t1) * 1000
        out.write(
            json.dumps(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "label": "hf-bf16-cpu",
                    "latency_ms": round(ms, 1),
                    "input_tokens": n_tok,
                    "probs": probs,
                    "gold": r["gold"],
                }
            )
            + "\n"
        )
        out.flush()
        print(f"{r['id'][:50]:50s} {ms / 1000:6.1f}s tokens={n_tok}", flush=True)
