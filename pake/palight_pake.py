"""PAKE-IA na box: a primeira a responder. A IA que escreve so entra quando o PAKE nao tem certeza.

Pasta de dados (o dono vai alimentando): blocos.json, aprendido.json e registro.jsonl.
Motores (nao mudam): significado.npz e a pasta entender, em PALIGHT_ENGINE/pake.
"""
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

from pakeia import PakeIA

SURE, GAP = 0.30, 0.06          # medido em 78 perguntas: 54 respondidas sozinho, nenhuma errada
SURE_LIGHT, GAP_LIGHT = 0.28, 0.10
HINT = 0.27                     # abaixo da certeza, mas serve de base para a IA que escreve
LONGEST = 300                   # pergunta de gente e curta; relatorio do CRM segue para a IA


class Brain:
    def __init__(self, data, engine):
        self.data, self.engine, self.lock = Path(data), Path(engine), threading.Lock()
        self.data.mkdir(parents=True, exist_ok=True)
        self.ia = self.read = None
        self.failed = 0.0
        self.build()

    def build(self):
        """Monta a base a partir de blocos.json quando ele muda."""
        source, ready = self.data / 'blocos.json', self.data / 'base.pake'
        meaning = self.engine / 'significado.npz'
        meaning = meaning if meaning.exists() else None
        stamp = str(source.stat().st_mtime_ns)
        mark = self.data / 'base.marca'
        self.blocks = json.loads(source.read_text('utf-8'))
        if not (ready.exists() and mark.exists() and mark.read_text() == stamp):
            new = self.data / 'base.nova.pake'
            PakeIA.prepare(self.blocks, new, meaning)
            for end in ('', '.sig.npz'):
                if Path(str(new) + end).exists():
                    Path(str(new) + end).replace(str(ready) + end)
            mark.write_text(stamp)
        self.ia = PakeIA(ready, meaning, self.data / 'aprendido.json')
        self.ia.KEY, self.ia.MEAN, self.ia.NEAR = (0.35, 0.65, 0.55) if meaning else (1.0, 0.0, 0.5)
        self.points = None

    def understand(self):
        """Abre a ramificacao de entender so na primeira pergunta. Sem ela, o PAKE segue com palavra-chave e significado."""
        if self.read is None and time.time() - self.failed > 300 and (self.engine / 'entender/pensa.onnx').exists():
            try:
                packs = str(self.engine.parent / 'ampliador/pacotes')
                if packs not in sys.path:
                    sys.path.insert(1, packs)
                from entende import Understand
                self.read = Understand(self.engine / 'entender', 3)
            except Exception as e:
                self.failed = time.time()
                print('PAKE sem a ramificacao de entender:', type(e).__name__, flush=True)
        if self.read is not None and self.points is None:
            cache = self.data / 'base.pontos.npz'
            stamp = (self.data / 'base.marca').read_text()
            if cache.exists():
                with np.load(cache) as d:
                    if str(d['marca']) == stamp:
                        self.points = d['texto'], d['chaves']
            if self.points is None:
                text, keys = [], []
                for block, b in self.blocks.items():
                    for name, r in b['ramos'].items():
                        n = name.replace('-', ' ')
                        text.append(self.read(f"passage: {block.replace('/', ' ')} {n}. {r['texto']}"))
                        keys.append(self.read(f"passage: {block.split('/')[-1]} {n} {r.get('chaves', '')}"))
                self.points = np.stack(text), np.stack(keys)
                with open(cache, 'wb') as f:
                    np.savez(f, texto=self.points[0], chaves=self.points[1], marca=stamp)
        return self.read is not None

    def rest(self):
        """Devolve a memoria antes de um trabalho pesado, como extrair uma arte."""
        with self.lock:
            self.read = None

    def score(self, question, context=''):
        total, key = self.ia.rank(question, context)
        if self.understand():
            x = self.read('query: ' + (f'{context}. {question}' if context else question))
            near = np.clip((np.maximum(self.points[0] @ x * 0.3 + self.points[1] @ x * 0.7, 0) - 0.74) / 0.16, 0, 1.2)
            return 0.5 * total + 0.5 * (0.7 * near + 0.3 * key), SURE, GAP
        return total, SURE_LIGHT, GAP_LIGHT

    def think(self, question, context='', source='painel'):
        """{'tipo': 'resposta' | 'base' | 'nao-sei' | ..., 'resposta', 'ramo', 'ms', 'bytes'}"""
        begin = time.perf_counter()
        question = str(question).strip()
        if not question or len(question) > LONGEST or question[0] in '{[<':
            return None
        with self.lock:
            before = self.ia.k.bytes + (self.read.opened if self.read else 0)
            quick = self.ia.think(question, context)
            if quick['tipo'] in ('saudacao', 'aprendido', 'conta'):
                found = {'tipo': quick['tipo'], 'resposta': quick['resposta'], 'ramo': (quick['ramos'] or ['conversa'])[0]}
            else:
                total, sure, gap = self.score(question, context)
                order = np.argsort(-total)
                top, second = float(total[order[0]]), float(total[order[1]]) if len(order) > 1 else 0.0
                name = self.ia.k.name(int(order[0]))
                if top >= sure and top - second >= gap:
                    found = {'tipo': 'resposta', 'resposta': self.ia.k.open(int(order[0])), 'ramo': name}
                elif top >= HINT:
                    near = [int(n) for n in order[:2] if total[n] >= HINT]
                    found = {'tipo': 'base', 'resposta': ' '.join(self.ia.k.open(n) for n in near), 'ramo': name}
                else:
                    found = {'tipo': 'nao-sei', 'resposta': '', 'ramo': ''}
                found['nota'], found['folga'] = round(top, 2), round(top - second, 2)
            found['bytes'] = self.ia.k.bytes + (self.read.opened if self.read else 0) - before
            found['ms'] = round((time.perf_counter() - begin) * 1000, 1)
        self.note(question, found, source)
        return found

    def note(self, question, found, source):
        """Registro para o dono corrigir: fica so na box, com as ultimas 400 perguntas. Dado pessoal nao entra."""
        if re.search(r'\d{7,}|@|senha|token|cpf|cnpj', question, re.I):
            question = '(pergunta com dado pessoal)'
        path = self.data / 'registro.jsonl'
        try:
            lines = path.read_text('utf-8').splitlines()[-399:] if path.exists() else []
            lines.append(json.dumps({'quando': round(time.time()), 'de': source, 'pergunta': question, 'tipo': found['tipo'],
                                     'ramo': found['ramo'], 'nota': found.get('nota'), 'ms': found['ms']}, ensure_ascii=False))
            temp = path.with_suffix('.tmp')
            temp.write_text('\n'.join(lines) + '\n', 'utf-8')
            temp.replace(path)
        except OSError:
            pass

    def teach(self, question, answer):
        with self.lock:
            self.ia.teach(question, answer)

    def report(self):
        path = self.data / 'registro.jsonl'
        rows = [json.loads(x) for x in path.read_text('utf-8').splitlines()] if path.exists() else []
        learned = self.data / 'aprendido.json'
        kinds = {}
        for r in rows:
            kinds[r['tipo']] = kinds.get(r['tipo'], 0) + 1
        return {'ramos': self.ia.k.count, 'blocos': len(self.blocks), 'ensinadas': len(json.loads(learned.read_text('utf-8'))) if learned.exists() else 0,
                'entender': self.read is not None, 'tipos': kinds, 'ultimas': rows[-12:][::-1]}
