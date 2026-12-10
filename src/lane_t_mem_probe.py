"""Lane T: RSS probe of the REAL serving process: numpy + onnxruntime only (no transformers/torch)."""
import os
import time
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / ".venv-tf" / "lane_t_artifacts"

import numpy as np
import onnxruntime as ort

so = ort.SessionOptions()
so.intra_op_num_threads = 1
sess = ort.InferenceSession(str(ART / "bert_tiny_int8.onnx"), so, providers=["CPUExecutionProvider"])
ids = np.zeros((32, 48), dtype="int64")
mask = np.ones((32, 48), dtype="int64")
tt = np.zeros((32, 48), dtype="int64")
out = sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": tt})
print(f"PROBE_PID={os.getpid()} session ok, output shape {out[0].shape}; sleeping 20s for RSS probe", flush=True)
time.sleep(20)
