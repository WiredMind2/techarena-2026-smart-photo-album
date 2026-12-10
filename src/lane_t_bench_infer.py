"""Lane T feasibility: inference latency benchmark.

- torch fp32, 1 thread, batch 32, 2000 captions (TITLE + GIST, max_len 48) -> extrapolate 10k
- ONNX export (opset 16) + dynamic-int8 quantization
- onnxruntime benchmark on 10k caption texts, intra_op_num_threads=1

Artifacts (onnx models) are written under .venv-tf/lane_t_artifacts/.
"""
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv-tf"
ART = VENV / "lane_t_artifacts"
ART.mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(VENV / "hf_cache"))

from lane_t_tokenize import MODEL, MAX_LEN, load_captions  # noqa: E402

BATCH = 32
FP32_ONNX = ART / "bert_tiny_fp32.onnx"
INT8_ONNX = ART / "bert_tiny_int8.onnx"


def enc_numpy(tok, texts):
    out = tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="np")
    ids = out["input_ids"].astype("int64")
    mask = out["attention_mask"].astype("int64")
    tt = out.get("token_type_ids")
    if tt is None:
        tt = __import__("numpy").zeros_like(ids)
    return ids, mask, tt.astype("int64")


def bench_torch(tok, texts):
    import torch
    from transformers import AutoModel

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"torch model params: {n_params/1e6:.2f}M")

    # pre-tokenize the 2000 captions (tokenizer cost measured separately)
    t0 = time.perf_counter()
    enc = tok(texts, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    tok_s = time.perf_counter() - t0
    print(f"tokenizer over {len(texts)} texts: {tok_s:.2f}s ({1000*tok_s/len(texts):.2f} ms/text)")

    ids, mask, tt = enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids")
    if tt is None:
        tt = torch.zeros_like(ids)
    with __import__("torch").no_grad():
        for i in range(0, min(BATCH * 5, len(texts)), BATCH):  # warmup 5 batches
            model(input_ids=ids[i:i + BATCH], attention_mask=mask[i:i + BATCH], token_type_ids=tt[i:i + BATCH])
        best = None
        for rep in range(3):
            t0 = time.perf_counter()
            for i in range(0, len(texts), BATCH):
                model(input_ids=ids[i:i + BATCH], attention_mask=mask[i:i + BATCH], token_type_ids=tt[i:i + BATCH])
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
    dt = best
    n_batches = (len(texts) + BATCH - 1) // BATCH
    print(f"torch fp32 1-thread (best-of-3): {dt:.2f}s for {len(texts)} captions ({1000*dt/len(texts):.2f} ms/caption, {1000*dt/n_batches:.1f} ms/batch of {BATCH})")
    print(f"torch fp32 extrapolated 10k: {dt * 10000 / len(texts):.1f}s")
    return model


def export_onnx(model, tok):
    import torch

    class Encoder(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            return out.last_hidden_state, out.last_hidden_state[:, 0]

    # STATIC shapes (batch=32, seq=48): torch 2.15's dynamo exporter resolves
    # dynamic dims to broken constants in this model's attention Reshape nodes.
    enc = tok(["hello world from athens"] * BATCH, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    tt = enc.get("token_type_ids")
    if tt is None:
        tt = torch.zeros_like(ids)
    kwargs = dict(
        opset_version=17,  # native LayerNormalization op (opset 16 downconvert fails)
        external_data=False,  # single-file model (torch 2.15 defaults to external weights)
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state", "cls_pooled"],
    )
    torch.onnx.export(Encoder(model).eval(), (ids, mask, tt), str(FP32_ONNX), **kwargs)
    print(f"ONNX fp32 written (static {BATCH}x{MAX_LEN}): {FP32_ONNX.name}  {FP32_ONNX.stat().st_size/1e6:.2f} MB")


def quantize():
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(FP32_ONNX), str(INT8_ONNX), weight_type=QuantType.QInt8)
    print(f"ONNX int8-dynamic written: {INT8_ONNX.name}  {INT8_ONNX.stat().st_size/1e6:.2f} MB")


def bench_ort(tok, texts_10k):
    import onnxruntime as ort

    ids, mask, tt = enc_numpy(tok, texts_10k)
    n = len(texts_10k)
    n_full = (n // BATCH) * BATCH  # static batch graph -> full batches only
    n_batches = n_full // BATCH
    for path in (FP32_ONNX, INT8_ONNX):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        for i in range(3):  # warmup
            sess.run(None, {"input_ids": ids[i*BATCH:(i+1)*BATCH], "attention_mask": mask[i*BATCH:(i+1)*BATCH], "token_type_ids": tt[i*BATCH:(i+1)*BATCH]})
        best = None
        for rep in range(3):
            t0 = time.perf_counter()
            for i in range(n_batches):
                b = i * BATCH
                sess.run(None, {"input_ids": ids[b:b+BATCH], "attention_mask": mask[b:b+BATCH], "token_type_ids": tt[b:b+BATCH]})
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        scaled = best * (10000 / n_full)
        tag = "fp32" if "fp32" in path.name else "int8-dynamic"
        print(f"ORT {tag} intra_op=1, static {BATCH}x{MAX_LEN}: best-of-3 {best:.2f}s per {n_full} captions ({1000*best/n_full:.2f} ms/caption); scaled 10k = {scaled:.2f}s")


def sanity(tok, texts):
    """fp32 ORT output vs torch output on one batch."""
    import numpy as np
    import torch
    import onnxruntime as ort
    from transformers import AutoModel

    torch.set_num_threads(1)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    ids, mask, tt = enc_numpy(tok, texts[:BATCH])
    ti = torch.from_numpy(ids)
    tm = torch.from_numpy(mask)
    ttt = torch.from_numpy(tt)
    with torch.no_grad():
        ref = model(input_ids=ti, attention_mask=tm, token_type_ids=ttt).last_hidden_state.numpy()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(FP32_ONNX), so, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": tt})[0]
    print(f"sanity fp32 ORT vs torch: max abs diff = {np.abs(ref - got).max():.3e}")


def main():
    texts = load_captions()
    print(f"captions loaded: {len(texts)}")
    texts2k = texts[:2000]
    texts10k = (texts2k * ((10000 // len(texts2k)) + 1))[:10000]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    model = bench_torch(tok, texts2k)
    export_onnx(model, tok)
    quantize()
    sanity(tok, texts2k)
    bench_ort(tok, texts10k)

    sizes = {
        "fp32_onnx_MB": round(FP32_ONNX.stat().st_size / 1e6, 2),
        "int8_onnx_MB": round(INT8_ONNX.stat().st_size / 1e6, 2),
    }
    print("SIZES_JSON:", json.dumps(sizes))


if __name__ == "__main__":
    main()
