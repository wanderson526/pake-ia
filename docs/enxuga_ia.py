"""Enxuga o dicionario da IA de conversa: mesmas contas, so com os pedacos de palavra que o portugues usa."""
import sys, re, pathlib, json, unicodedata; V = pathlib.Path(sys.argv[1]); sys.path[:0] = [str(V / 'lib'), str(V)]; import numpy as np, gguf; from gguf import GGUFReader, GGUFWriter, GGUFValueType as T
r = GGUFReader(str(V / 'modelo/opt/palight-ia/modelos/conversa.gguf')); nomes = [x.name for x in r.tensors]; print('saida separada do dicionario:', 'output.weight' in nomes, '| tensores', len(nomes))
ler = lambda n: [bytes(r.fields[n].parts[i]) for i in r.fields[n].data]; tok = ler('tokenizer.ggml.tokens'); tipo = np.array([int(r.fields['tokenizer.ggml.token_type'].parts[i][0]) for i in r.fields['tokenizer.ggml.token_type'].data]); mer = ler('tokenizer.ggml.merges'); onde = {t: i for i, t in enumerate(tok)}; ordem = {m: i for i, m in enumerate(mer)}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
B = {b: chr(c) for b, c in zip(bs, cs)}; fica = {i for i in range(len(tok)) if tipo[i] != 1 or len(tok[i].decode('utf-8', 'replace')) == 1}
feito = set()
def poe(p):
    """Guarda o pedaco final e todos os intermediarios que levam ate ele."""
    if p in feito: return
    feito.add(p); w = [B[b] for b in p.encode()]
    while len(w) > 1:
        m, i = min((ordem.get(f'{w[i]} {w[i+1]}'.encode(), 10**9), i) for i in range(len(w) - 1))
        if m == 10**9: break
        w[i:i + 2] = [w[i] + w[i + 1]]; fica.add(onde[w[i].encode()])
corte = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?[^\s\w]+|_+|\s*[\r\n]+|\s+(?!\S)|\s+")
W = [l.split(' ')[0] for l in (V / 'palavras.txt').read_text('utf-8').splitlines()]
for w in W:
    for f in {w, w.capitalize(), w.upper(), unicodedata.normalize('NFD', w).encode('ascii', 'ignore').decode()}: poe(f); poe(' ' + f)
for f in ('volume.txt', 'base.py', 'pakeia.py', 'pake3.py'):
    for p in corte.findall((V / f).read_text('utf-8-sig')): poe(p)
for a in ' .,;:!?"\'()[]{}<>/\\|@#$%^&*-_=+~`°ºª–—“”‘’…•✅❌👍😊\n\t':
    for b in ('', ' ', '\n', '\n\n', '**', '.', ',', a, a * 3): poe(a + b); poe(' ' + a + b)
modelo_conversa = r.fields['tokenizer.chat_template'].contents(); antes = len(fica)
for x in corte.findall(modelo_conversa) + corte.findall('system\nuser\nassistant\n<think>\n\n</think>\n\n system user assistant tool think'): poe(x)
print('pedacos do formato da conversa que faltavam:', len(fica) - antes)
volta = {c: b for b, c in B.items()}
def latina(p):
    try: x = bytes(volta[c] for c in p.decode()).decode()
    except (KeyError, UnicodeDecodeError): return False
    return all(ord(c) < 0x250 or 0x2000 <= ord(c) < 0x2300 for c in x)
for x in ('°C', ' °C', 'ºC', 'º', 'DTF', ' DTF', 'cm', 'mm', 'DPI', 'PNG', 'SVG', 'CMYK', 'RGB', 'WhatsApp', 'g/m²', 'm²', 'R$', ' R$'): poe(x)
for m in mer[:95000]:
    if latina(m.replace(b' ', b'', 1)): fica.add(onde[m.replace(b' ', b'', 1)])
muda = True
while muda:       # todo pedaco que fica precisa do caminho ate ele
    muda = False
    for m in mer:
        a, b = m.split(b' ', 1)
        if onde.get(a + b) in fica and (onde[a] not in fica or onde[b] not in fica): fica |= {onde[a], onde[b]}; muda = True
L = np.array(sorted(fica)); novo = {int(x): i for i, x in enumerate(L)}; M = [m for m in mer if onde.get(m.replace(b' ', b'', 1)) in novo and all(onde[x] in novo for x in m.split(b' ', 1))]; print('pedacos', len(L), 'de', len(tok), '| juncoes', len(M), 'de', len(mer))
arq = V / 'modelo/conversa-pt.gguf'; w = GGUFWriter(str(arq), r.fields['general.architecture'].contents())
for k, f in r.fields.items():
    if k.startswith('GGUF.') or k == 'general.architecture': continue
    if k == 'tokenizer.ggml.tokens': w.add_token_list([tok[i] for i in L])
    elif k == 'tokenizer.ggml.token_type': w.add_token_types([int(tipo[i]) for i in L])
    elif k == 'tokenizer.ggml.merges': w.add_token_merges(M)
    elif k.endswith('_token_id'): w.add_uint32(k, novo[int(f.contents())])
    elif k.endswith('.vocab_size'): w.add_uint32(k, len(L))
    else: w.add_key_value(k, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == T.ARRAY else None)
for x in r.tensors:
    d = x.data if x.name not in ('token_embd.weight', 'output.weight') else np.asarray(x.data).reshape(len(tok), -1)[L]; w.add_tensor(x.name, np.asarray(d), raw_dtype=x.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); np.save(V / 'modelo/fica.npy', L); print('arquivo', round(arq.stat().st_size / 1e6), 'MB, era', round((V / 'modelo/opt/palight-ia/modelos/conversa.gguf').stat().st_size / 1e6))
