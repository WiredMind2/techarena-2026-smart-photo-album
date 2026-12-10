"""Lane T feasibility: fine-tune speed estimate on 1 core.

Measures forward+backward+step over 500 captions (batch 32, max_len 48,
torch.set_num_threads(1)) with a 19-label classification head, then
extrapolates to one epoch over ~57k captions and a 4-epoch fine-tune.
"""
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-tf"
os.environ.setdefault("HF_HOME", str(VENV / "hf_cache"))

from lane_t_tokenize import MODEL, MAX_LEN, load_captions  # noqa: E402

BATCH = 32
N_MEASURE = 500
LABELS = 19  # project AGENTS.md: 19 category names (KIT seam)


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    texts = load_captions()
    texts = (texts * 100)[:N_MEASURE]  # 500 captions even if the 2 files hold fewer
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    labels = torch.randint(0, LABELS, (len(texts),))

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=LABELS)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

    n_steps = (len(texts) + BATCH - 1) // BATCH
    print(f"measuring {len(texts)} captions = {n_steps} steps of {BATCH} at max_len {MAX_LEN}")

    timings = []
    for step, i in enumerate(range(0, len(texts), BATCH)):
        sl = slice(i, i + BATCH)
        t0 = time.perf_counter()
        out = model(input_ids=enc["input_ids"][sl], attention_mask=enc["attention_mask"][sl],
                    token_type_ids=enc.get("token_type_ids") if enc.get("token_type_ids") is None else enc["token_type_ids"][sl],
                    labels=labels[sl])
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        timings.append(time.perf_counter() - t0)

    warm = 3
    measured = timings[warm:]
    per_step = sum(measured) / len(measured)
    print(f"per-step (mean of {len(measured)} steps after {warm} warmup): {1000*per_step:.1f} ms")
    measured_500 = per_step * n_steps
    print(f"measured 500 captions (excl. warmup): {measured_500:.1f}s")

    per_epoch = measured_500 * (57000 / N_MEASURE)
    print(f"extrapolated epoch over 57k captions: {per_epoch:.0f}s ({per_epoch/60:.1f} min)")
    print(f"4-epoch fine-tune: {4*per_epoch:.0f}s ({4*per_epoch/60:.1f} min)")


if __name__ == "__main__":
    main()
