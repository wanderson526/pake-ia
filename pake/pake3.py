"""PAKE V3: blocos de conhecimento com ramificacoes que abrem sozinhas.

Um arquivo so. Cada ramificacao e compactada em separado, mas todas do mesmo dominio dividem um dicionario: o que se
repete fica guardado uma vez. A busca por palavra-chave e contexto le o indice; so a ramificacao escolhida e aberta.
Usa apenas a biblioteca padrao do Python, para rodar igual na box (ARM) e no PC.
"""
import collections
import json
import math
import mmap
import re
import struct
import unicodedata
import zlib

MAGIC = b'PAKE3\0'
STOP = set('a o as os um uma uns umas de do da dos das em no na nos nas por para pra com sem e ou que se ao aos eu voce '
           'me meu minha seu sua isso esse essa este esta qual quais quanto quantos quantas como quando onde porque ser '
           'e sao esta estao tem ter foi vai posso pode devo deve preciso quero fazer faz usar uso mais muito ja la ai'.split())


def plain(text):
    return unicodedata.normalize('NFD', text.lower()).encode('ascii', 'ignore').decode()


def stem(w):
    """Raiz simples do portugues: camisetas, camiseta e camisetinha apontam para o mesmo conhecimento."""
    for end, new in (('coes', 'cao'), ('oes', 'ao'), ('aes', 'ao'), ('ais', 'al'), ('eis', 'el'), ('ois', 'ol'), ('ns', 'm')):
        if len(w) > 4 and w.endswith(end):
            return w[:-len(end)] + new
    if len(w) > 3 and w.endswith('s'):
        w = w[:-1]
    for end in ('ando', 'endo', 'indo', 'ado', 'ada', 'ido', 'ida', 'ar', 'er', 'ir', 'ou', 'a', 'o', 'e'):
        if len(w) - len(end) >= 4 and w.endswith(end):
            return w[:-len(end)]
    return w


def words(text):
    return [stem(w) for w in re.findall(r'[a-z0-9]+', plain(text)) if w not in STOP and len(w) > 1]


def dictionary(texts, size=24000):
    """Junta os trechos que mais se repetem entre ramificacoes. O zlib aproveita melhor o que fica no fim."""
    count = collections.Counter()
    for t in texts:
        parts = t.split(' ')
        seen = set()
        for n in (3, 5):
            for i in range(len(parts) - n + 1):
                seen.add(' '.join(parts[i:i + n]))
        count.update(seen)
    out, used = [], 0
    for piece, n in sorted(((p, n) for p, n in count.items() if n > 1), key=lambda x: -(x[1] - 1) * len(x[0])):
        if any(piece in o for o in out[-60:]):
            continue
        used += len(piece.encode()) + 1
        if used > size:
            break
        out.append(piece)
    return ' '.join(reversed(out)).encode()


def build(path, blocks):
    """blocks: {'dominio/bloco': {'chaves': 'palavras do bloco', 'ramos': {'nome': {'texto', 'chaves', 'refs'}}}}"""
    branches, postings, length = [], collections.defaultdict(dict), []
    for block, b in blocks.items():
        for name, r in b['ramos'].items():
            n = len(branches)
            branches.append((block, name, r['texto'], r.get('refs', [])))
            weight = collections.Counter()
            for text, w in ((r['texto'], 1), (r.get('chaves', ''), 4), (name, 4), (b.get('chaves', ''), 1.5), (block, 1.5)):
                for t in set(words(text.replace('/', ' ').replace('-', ' '))):
                    weight[t] += w
            length.append(sum(weight.values()))
            for t, w in weight.items():
                postings[t][n] = w
    shared = dictionary([b[2] for b in branches])
    data, table = bytearray(), []
    for block, name, text, refs in branches:
        z = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zdict=shared) if shared else zlib.compressobj(9, zlib.DEFLATED, -15, 9)
        raw = text.encode()
        packed = z.compress(raw) + z.flush()
        table.append((len(data), len(packed), len(raw)))
        data += packed
    ids = {f'{b[0]}/{b[1]}': i for i, b in enumerate(branches)}
    average, total = sum(length) / max(1, len(length)), len(branches)
    terms, lists = [], bytearray()
    for t in sorted(postings):
        rows = postings[t]
        rare = math.log(1 + (total - len(rows) + 0.5) / (len(rows) + 0.5))       # palavra rara vale mais que palavra comum
        start = len(lists)
        for n, w in rows.items():
            score = rare * w * 2.2 / (w + 1.2 * (0.25 + 0.75 * length[n] / average))
            lists += struct.pack('<IH', n, min(65535, round(score * 1000)))
        terms.append((t.encode(), start, len(rows)))
    names = zlib.compress(json.dumps([[b[0], b[1], [ids[r] for r in b[3] if r in ids]] for b in branches], ensure_ascii=False).encode(), 9)
    keys = b''.join(k + b'\0' for k, _, _ in terms)
    keyrows = b''.join(struct.pack('<III', p, s, n) for p, (_, s, n) in zip(_starts(terms), terms))
    parts = [shared, names, keys, keyrows, bytes(lists), b''.join(struct.pack('<III', *t) for t in table), bytes(data)]
    with open(path, 'wb') as f:
        f.write(MAGIC + struct.pack('<II', len(branches), len(terms)))
        at = f.tell() + 8 * len(parts)
        for p in parts:
            f.write(struct.pack('<II', at, len(p)))
            at += len(p)
        for p in parts:
            f.write(p)
    return at


def _starts(terms):
    at = 0
    for k, _, _ in terms:
        yield at
        at += len(k) + 1


class Pake:
    def __init__(self, path):
        self.file = open(path, 'rb')
        self.m = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if self.m[:6] != MAGIC:
            raise ValueError('Arquivo de conhecimento invalido.')
        self.count, self.terms = struct.unpack_from('<II', self.m, 6)
        self.parts = [struct.unpack_from('<II', self.m, 14 + 8 * i) for i in range(7)]
        self.shared = self.m[self.parts[0][0]:sum(self.parts[0])]
        self.names = json.loads(zlib.decompress(self.m[self.parts[1][0]:sum(self.parts[1])]))
        self.opened = self.bytes = 0

    def rows(self, term):
        """Procura a palavra no indice, em disco, por metades: nao carrega o indice inteiro."""
        want, low, high = term.encode(), 0, self.terms - 1
        while low <= high:
            mid = (low + high) // 2
            at, start, n = struct.unpack_from('<III', self.m, self.parts[3][0] + 12 * mid)
            at += self.parts[2][0]
            word = self.m[at:self.m.find(b'\0', at)]
            if word == want:
                return struct.iter_unpack('<IH', self.m[self.parts[4][0] + start:self.parts[4][0] + start + 6 * n])
            if word < want:
                low = mid + 1
            else:
                high = mid - 1
        return ()

    def search(self, text, context='', limit=3):
        """Devolve [(ramificacao, nota, cobertura)], da melhor para a pior. O contexto desempata, nao decide sozinho."""
        score, hits = collections.Counter(), collections.Counter()
        asked = set(words(text))
        for t in asked:
            for n, s in self.rows(t):
                score[n] += s
                hits[n] += 1
        for t in set(words(context)) - asked:
            for n, s in self.rows(t):
                if n in score:
                    score[n] += s * 0.25
        return [(n, s / 1000, hits[n] / max(1, len(asked))) for n, s in score.most_common(limit)]

    def open(self, n):
        """Abre uma ramificacao so. O resto do bloco continua fechado."""
        start, size, raw = struct.unpack_from('<III', self.m, self.parts[5][0] + 12 * n)
        start += self.parts[6][0]
        z = zlib.decompressobj(-15, zdict=self.shared) if self.shared else zlib.decompressobj(-15)
        text = z.decompress(self.m[start:start + size]) + z.flush()
        self.opened += 1
        self.bytes += raw
        return text.decode()

    def name(self, n):
        return f'{self.names[n][0]}/{self.names[n][1]}'

    def linked(self, n):
        return self.names[n][2]
