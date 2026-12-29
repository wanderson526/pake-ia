"""Ramificacao de entender. O dicionario fica no disco: cada pergunta abre so as linhas das palavras dela."""
from pathlib import Path

import numpy as np

WIDTH = 384


class Understand:
    def __init__(self, folder, threads=4):
        import onnxruntime as ort
        import sentencepiece as spm
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.enable_cpu_mem_arena, o.log_severity_level = threads, False, 3
        folder = Path(folder)
        self.net = ort.InferenceSession(str(folder / 'pensa.onnx'), o, providers=['CPUExecutionProvider'])
        self.sp = spm.SentencePieceProcessor(model_file=str(folder / 'sp.model'))
        self.file = open(folder / 'palavras.bin', 'rb', buffering=0)
        self.inputs = [i.name for i in self.net.get_inputs()]
        self.opened = 0

    def __call__(self, text):
        ids = [0] + [x + 1 if x else 3 for x in self.sp.encode(text)][:200] + [2]
        rows = bytearray()
        for i in ids:
            self.file.seek(i * WIDTH)
            rows += self.file.read(WIDTH)
        self.opened += len(rows)
        a = np.array([ids], np.int64)
        d = {'input_ids': a, 'attention_mask': np.ones_like(a), 'token_type_ids': np.zeros_like(a)}
        words = np.frombuffer(rows, np.uint8).reshape(1, len(ids), WIDTH)
        h = self.net.run(None, {k: d.get(k, words) for k in self.inputs})[0][0].mean(0)
        return h / np.linalg.norm(h)
