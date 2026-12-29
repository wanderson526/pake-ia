"""Mapa publico de significados (fastText, portugues, CC BY-SA 3.0): le so o comeco do arquivo, onde estao as palavras mais usadas."""
import sys, zlib, urllib.request, pathlib, unicodedata, re, time; import numpy as np; V = pathlib.Path(sys.argv[1]); LIN, D, N = int(sys.argv[2]), 64, int(sys.argv[3]); sys.path.insert(0, str(V)); from pake3 import STOP
plano = lambda t: unicodedata.normalize('NFD', t.lower()).encode('ascii', 'ignore').decode(); t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request('https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.pt.300.vec.gz', headers={'User-Agent': 'curl/8'}), timeout=60); z = zlib.decompressobj(31); resto = b''; P = {}; n = baixado = 0
while n < LIN and time.time() - t0 < 130:
    b = r.read(1 << 18); baixado += len(b)
    if not b: break
    L = (resto + z.decompress(b)).split(b'\n'); resto = L.pop()
    for l in L:
        n += 1
        if n == 1: continue
        w, _, x = l.partition(b' '); q = plano(w.decode('utf-8', 'replace'))
        if q.isalpha() and len(q) > 1 and q not in P and q not in STOP and len(P) < N: P[q] = np.array(x.split()[:300], np.float32)
r.close(); print('linhas', n, 'baixei MB', baixado >> 20, 'palavras', len(P), f'{time.time() - t0:.0f}s')
X = np.stack(list(P.values())); X -= X.mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6; val, vec = np.linalg.eigh(X.T @ X / len(X)); X = X @ vec[:, ::-1][:, :D]; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
q = np.clip(np.round(X * 127 / np.abs(X).max()), -127, 127).astype(np.int8); W = list(P); np.savez_compressed(V / 'sigft.npz', p=np.array(W), v=q); print('ramificacao de significados', round((V / 'sigft.npz').stat().st_size / 1e6, 2), 'MB'); I = {a: i for i, a in enumerate(W)}
for w in ('descolando', 'camiseta', 'preto', 'borrada', 'algodao', 'costas', 'crianca', 'quente', 'lavar', 'silk', 'estampa'):
    s = X @ X[I[w]] if w in I else None; print(w, '->', [f'{W[j]} {s[j]:.2f}' for j in np.argsort(-s)[1:9]] if s is not None else 'fora do mapa')
