"""PAKE-IA: uma IA feita do sistema de ramificacoes, sem modelo de linguagem.

entender (palavra-chave + significado + contexto) -> escolher ramificacoes -> abrir so elas -> calcular se preciso ->
compor -> conferir se sabe -> responder ou perguntar -> aprender.
"""
import collections
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from pake3 import STOP, Pake, build, plain, stem

GREET = re.compile(r'^\s*(oi+|ola|bom dia|boa tarde|boa noite|e ai|tudo bem)\b[\s!?.,]*(tudo bem|tudo bom)?[\s!?.]*$')
FOLLOW = re.compile(r'^\s*(e|mas e|entao|tambem)\b|\b(isso|esse|essa|nele|nela|dele|dela)\b')


class Meaning:
    """Ramificacao de significados: cada palavra e um ponto no espaco, guardado em 64 numeros de 1 byte."""
    def __init__(self, path):
        d = np.load(path)
        self.words = {w: i for i, w in enumerate(d['p'].tolist())}
        self.v = d['v']

    def get(self, word):
        i = self.words.get(word)
        if i is None and word.endswith('s'):
            i = self.words.get(word[:-1])
        if i is None:
            return None
        x = self.v[i].astype(np.float32)
        return x / (np.linalg.norm(x) + 1e-6)


class Tools:
    """Ferramentas exatas: conta nao se adivinha."""
    NUMBER = r'(\d+(?:[.,]\d+)?)'

    @staticmethod
    def f(x):
        return float(x.replace('.', '').replace(',', '.')) if ',' in x else float(x)

    @staticmethod
    def show(x, places=1):
        s = f'{x:,.{places}f}'.replace(',', '_').replace('.', ',').replace('_', '.')
        return s.rstrip('0').rstrip(',') if ',' in s else s

    def run(self, text):
        q = plain(text)
        N = self.NUMBER
        m = re.search(N + r'\s*(?:x|por)\s*' + N + r'\s*(?:px|pixels?|pontos)', q) or re.search(N + r'()\s*(?:px|pixels?)\b', q)
        if m and re.search(r'\bcm\b|centimetro|tamanho|grande|imprim|estampa', q):
            sides = [self.f(x) / 118.11 for x in m.groups() if x]
            return 'A 300 DPI, essa imagem dá ' + ' × '.join(self.show(s) for s in sides) + ' cm.'
        m = re.search(N + r'\s*cm\b', q) or re.search(N + r'\s*centimetros?', q)
        if m and re.search(r'pixel|px|resolucao|pontos', q):
            return f'Para {self.show(self.f(m[1]))} cm a 300 DPI são {self.show(round(self.f(m[1]) * 118.11), 0)} pixels.'
        m = re.search(r'(?:quanto (?:e|da|fica)|calcul\w+|some|soma)?\s*' + N + r'\s*(\+|-|\*|x|vezes|mais|menos|/|dividido por)\s*' + N, q)
        if m and (re.search(r'quanto|calcul|soma|\+|\*|/|vezes|dividido', q)):
            a, b, op = self.f(m[1]), self.f(m[3]), m[2]
            if op in ('/', 'dividido por') and not b:
                return 'Não dá para dividir por zero.'
            r = a + b if op in ('+', 'mais') else a - b if op in ('-', 'menos') else a * b if op in ('*', 'x', 'vezes') else a / b
            return f'{self.show(a, 2)} {"×" if op in ("*", "x", "vezes") else "+" if op == "mais" else "−" if op in ("-", "menos") else "÷" if op in ("/", "dividido por") else op} {self.show(b, 2)} = {self.show(r, 2)}.'
        return None


class PakeIA:
    KEY, MEAN, CONTEXT, NEAR = 0.55, 0.45, 0.35, 0.45
    SURE, MAYBE = 0.42, 0.33

    def __init__(self, knowledge, meaning=None, learned=None):
        self.k, self.m, self.tools = Pake(knowledge), Meaning(meaning) if meaning else None, Tools()
        self.learned = Path(learned) if learned else None
        self.last = []
        side = Path(str(knowledge) + '.sig.npz')
        self.pairs = None
        if self.m and side.exists():
            d = np.load(side)
            self.pairs = (d['v'].astype(np.float32) / 127, d['peso'], d['inicio'])

    @staticmethod
    def raw(text):
        return [w for w in re.findall(r'[a-z0-9]+', plain(text)) if w not in STOP and len(w) > 1]

    def rare(self, word):
        n = sum(1 for _ in self.k.rows(stem(word)))
        return math.log(1 + (self.k.count + 1) / (n + 0.5))

    def vector(self, text):
        parts = [(self.m.get(w), min(4.0, self.rare(w))) for w in self.raw(text)]
        parts = [(v, r) for v, r in parts if v is not None]
        if not parts:
            return None
        x = sum(v * r for v, r in parts)
        return x / (np.linalg.norm(x) + 1e-6)

    @classmethod
    def prepare(cls, blocks, knowledge, meaning=None):
        """Monta a base e, ao lado, um ponto de significado por ramificacao."""
        build(knowledge, blocks)
        ia = cls(knowledge, meaning)
        if ia.m:
            rows, weight, start = [], [], [0]
            for block, b in blocks.items():
                for name, r in b['ramos'].items():
                    here = {}
                    for text, w in ((r['texto'], 0.75), (block.replace('/', ' ') + ' ' + b.get('chaves', ''), 0.8), (r.get('chaves', ''), 1.0), (name.replace('-', ' '), 1.0)):
                        for word in ia.raw(text):
                            here[word] = max(w, here.get(word, 0))
                    for word, w in here.items():
                        v = ia.m.get(word)
                        if v is not None:
                            rows.append(np.round(v * 127))
                            weight.append(w)
                    start.append(len(rows))
            with open(str(knowledge) + '.sig.npz', 'wb') as f:
                np.savez_compressed(f, v=np.stack(rows).astype(np.int8), peso=np.array(weight, np.float32), inicio=np.array(start))
            ia = cls(knowledge, meaning)
        return ia

    def meet(self, text):
        """Cada palavra da pergunta procura a parceira mais proxima em cada ramificacao. Parente distante nao conta."""
        v, weight, start = self.pairs
        got = np.zeros(self.k.count, np.float32)
        whole = 0.0
        for w in dict.fromkeys(self.raw(text)):
            r = min(4.0, self.rare(w))
            whole += r
            x = self.m.get(w)
            if x is None:
                for n, _ in self.k.rows(stem(w)):
                    got[n] += r
                continue
            near = np.clip((v @ x - self.NEAR) / (1 - self.NEAR), 0, 1) * weight
            got += r * np.maximum.reduceat(near, start[:-1])
        return got / whole if whole else got

    def rank(self, text, context=''):
        """Nota de 0 a 1 para cada ramificacao: palavra-chave e significado se completam."""
        score = collections.Counter()
        asked = [(w, 1.0) for w in dict.fromkeys(self.raw(text))]
        best = sum(min(4.0, self.rare(w)) * 2.2 for w, _ in asked) or 1
        for w, weight in asked:
            for n, s in self.k.rows(stem(w)):
                score[n] += weight * s / 1000
        key = np.zeros(self.k.count, np.float32)
        for n, s in score.items():
            key[n] = min(1.0, s / best)
        total = self.KEY * key
        if self.pairs is not None and asked:
            total = total + self.MEAN * self.meet(text)
        if context:
            total = total + self.CONTEXT * self.rank(context)[0] * (total > 0.05)
        return total, key

    def think(self, text, context=None):
        """Devolve o caminho todo: o que entendeu, o que abriu e quao segura esta."""
        begin = time.perf_counter()
        opened = self.k.bytes
        q = plain(text).strip()
        done = lambda kind, answer, **x: {'tipo': kind, 'resposta': answer, 'abriu_bytes': self.k.bytes - opened,
                                          'ms': round((time.perf_counter() - begin) * 1000, 2), **x}
        if GREET.match(q):
            return done('saudacao', 'Oi! Em que posso ajudar na sua estampa?', ramos=[])
        exact = self.recall(q)
        if exact:
            return done('aprendido', exact, ramos=['aprendido'])
        number = self.tools.run(text)
        if number:
            return done('conta', number, ramos=['ferramentas/calculo'])
        if context is None:
            context = self.last[-1] if self.last and (FOLLOW.search(q) or len(self.raw(text)) < 2) else ''
        total, _ = self.rank(text, context)
        order = np.argsort(-total)[:3]
        top = float(total[order[0]]) if len(order) else 0.0
        names = [self.k.name(int(n)) for n in order]
        notes = [round(float(total[n]), 2) for n in order]
        if top < self.MAYBE:
            return done('nao-sei', 'Isso eu ainda não sei. Você pode me ensinar ou perguntar de outro jeito?', ramos=names, notas=notes)
        self.last = (self.last + [text])[-4:]
        answer = self.k.open(int(order[0]))
        if top < self.SURE:
            return done('talvez', f'Acho que você quer saber sobre {names[0].split("/", 1)[1].replace("/", ", ").replace("-", " ")}: {answer}', ramos=names, notas=notes)
        return done('resposta', answer, ramos=names, notas=notes)

    def recall(self, q):
        if not self.learned or not self.learned.exists():
            return None
        return json.loads(self.learned.read_text('utf-8')).get(' '.join(sorted(stem(w) for w in self.raw(q))))

    def teach(self, question, answer):
        """O dono ensina uma vez; na proxima ela responde na hora, mesmo com as palavras em outra ordem."""
        data = json.loads(self.learned.read_text('utf-8')) if self.learned.exists() else {}
        data[' '.join(sorted(stem(w) for w in self.raw(question)))] = answer
        temp = self.learned.with_suffix('.tmp')
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), 'utf-8')
        temp.replace(self.learned)
