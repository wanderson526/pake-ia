"""Confere a PAKE-IA com as perguntas de perguntas.json.

python testes/prova.py            so palavra-chave, sem baixar nada
python testes/prova.py MOTORES    com significado.npz e a pasta entender dentro de MOTORES
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'pake'))
from palight_pake import Brain

asks = json.loads((ROOT / 'testes/perguntas.json').read_text('utf-8'))
engine = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'motores'
folder = Path(tempfile.mkdtemp())
shutil.copy(ROOT / 'exemplos/estamparia.json', folder / 'blocos.json')
brain = Brain(folder, engine)
sums = alone = wrong = passed = right = opened = 0
for a in asks['dentro']:
    found = brain.think(a['pergunta'], a['contexto'])
    opened += found['bytes']
    hit = found['ramo'] in a['ramos']
    if found['tipo'] == 'conta':
        sums += 1
        continue
    if found['tipo'] == 'resposta':
        alone += 1
        wrong += not hit
    else:
        passed += 1
        right += hit
    if not hit:
        print(f"  {found['tipo']:8} {a['pergunta']} -> {found['ramo'] or '-'}")
invented = [q for q in asks['fora'] if brain.think(q)['tipo'] == 'resposta']
n = len(asks['dentro'])
print(f'respondeu sozinha {alone} de {n}, erradas {wrong}; fez a conta em {sums}; passou adiante {passed}, com a ramificacao certa em {right}')
print(f"fora do assunto: respondeu {len(invented)} de {len(asks['fora'])} (o certo e 0)")
print(f'abriu em media {opened / n:.0f} bytes por pergunta')
light = brain.ia.m is None                      # so palavra-chave: 1 errada e o conhecido
sys.exit(1 if wrong > light or invented else 0)