"""Converse com a PAKE-IA no terminal: python experimente.py

"ensina: pergunta = resposta" ensina uma resposta nova. Linha vazia sai.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pake'))
from palight_pake import Brain

data = ROOT / 'dados'
data.mkdir(exist_ok=True)
if not (data / 'blocos.json').exists():
    shutil.copy(ROOT / 'exemplos/estamparia.json', data / 'blocos.json')
brain = Brain(data, ROOT / 'motores')
print(f'{brain.ia.k.count} ramificacoes prontas. Pergunte (linha vazia sai).')
while True:
    try:
        text = input('> ').strip()
    except EOFError:
        break
    if not text:
        break
    if text.lower().startswith('ensina:') and '=' in text:
        question, answer = text[7:].split('=', 1)
        brain.teach(question.strip(), answer.strip())
        print('Aprendi.')
        continue
    found = brain.think(text)
    if found is None:
        print('Pergunta longa demais.')
        continue
    head = {'base': 'Nao tenho certeza, mas achei isto: ', 'nao-sei': 'Isso eu ainda nao sei.'}.get(found['tipo'], '')
    print(head + found['resposta'])
    print(f"  [{found['ramo'] or 'nenhuma ramificacao'} | {found['bytes']} bytes | {found['ms']} ms]")