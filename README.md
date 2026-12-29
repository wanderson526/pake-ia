# PAKE-IA

**Uma IA feita de ramificações de conhecimento, para máquinas pequenas.**

PAKE significa *Palight Adaptive Knowledge Engine*. A meta é fazer mais com menos e chegar ao mesmo resultado: em vez de passar toda pergunta por um modelo grande, a PAKE-IA encontra a ramificação certa, abre só aquele pedaço e responde. O modelo de linguagem só entra quando ela não tem certeza.

Ela nasceu para rodar em uma TV box MXQ (Allwinner H313, 1 GB de RAM), ajudando uma estamparia.

> Projeto em desenvolvimento. O sistema completo passou nos testes em uma box virtual. A medição na box de verdade ainda não foi feita.

## Experimente

Precisa de Python 3.10 ou mais novo e do numpy. Não baixa nenhum modelo.

```
pip install numpy
python experimente.py
```

```
> qual temperatura uso na caneca
Caneca precisa ter camada de resina para sublimação. Faixa usual: 180 a 200 °C por 120 a 180 segundos...
  [producao/sublimacao/caneca | 294 bytes | 1.7 ms]
> ensina: voces entregam no domingo = Nao, so em dias uteis.
Aprendi.
```

## Como funciona

1. **Entender:** junta palavra-chave, significado das palavras e contexto da conversa.
2. **Escolher:** dá uma nota para cada ramificação.
3. **Abrir só o necessário:** cada ramificação é comprimida sozinha dentro de um arquivo único. Só a escolhida é descomprimida.
4. **Calcular:** contas e conversões de pixel para centímetro usam uma ferramenta exata, não adivinhação.
5. **Conferir se sabe:** com certeza, responde. Com dúvida, entrega a ramificação como base para um modelo de linguagem. Sem base, diz que não sabe.
6. **Aprender:** o dono ensina uma resposta e ela passa a valer na hora.

| Arquivo | O que faz |
|---|---|
| `pake/pake3.py` | O formato do arquivo e a busca em disco |
| `pake/pakeia.py` | Significado, contexto, contas e aprendizado |
| `pake/entende.py` | Compreensão de frases com o dicionário em disco |
| `pake/palight_pake.py` | Decide entre responder, passar adiante ou dizer que não sabe |
| `pake/regra.py`, `pake/governo.py` | Ajustam a frequência do processador pela temperatura (H313) |
| `docs/` | Scripts usados para preparar os modelos e o mapa de significados |

## Como ensinar um assunto novo

Edite `dados/blocos.json`. Cada bloco tem ramificações, e cada ramificação tem um texto curto e as palavras que as pessoas usam:

```json
{
  "loja/entrega": {
    "chaves": "frete envio correio",
    "ramos": {
      "prazo": {"texto": "Escreva aqui a resposta.", "chaves": "demora dias chega", "refs": []}
    }
  }
}
```

## Resultados

| Medida | Antes | Com PAKE |
|---|---|---|
| Acertos em 28 perguntas do ramo | 6 (modelo de 0,8 bilhão sozinho) | 28 (ramificação certa aberta direto) |
| O mesmo modelo recebendo a ramificação | 6 | 27 |
| Texto aberto por pergunta, com 4.838 ramificações | 899.077 bytes | 128 bytes |
| Tempo de busca na box virtual | 98 ms | 8 ms |
| Memória da parte que entende frases | 264 MB | 149 MB, com resultado idêntico em 126 frases |

Com todas as partes ligadas, em 78 perguntas ela respondeu 53 sozinha, todas certas. Passou 24 para o modelo de linguagem, 12 delas com a ramificação certa.

### Limites que já conhecemos

- **A base de exemplo e as perguntas foram escritas pela mesma equipe.** Falta provar com perguntas reais de clientes. Os limites de certeza também foram ajustados com essas perguntas.
- Em 50 perguntas novas, a ramificação certa ficou em primeiro lugar em 36, e entre as três primeiras em 43.
- Só com palavra-chave, sem os motores de significado, ela erra 1 das 28 perguntas.
- Ela responde com o texto guardado. Para escrever livremente ainda precisa de um modelo de linguagem.
- O sistema foi pensado para português.

## Teste

```
python testes/prova.py
```

Para testar com significado, passe a pasta onde estão `significado.npz` e `entender/`. Esses arquivos não ficam neste repositório; `docs/` mostra como foram feitos.

## Como ajudar

- Perguntas reais, sem dados pessoais, que ela errou ou não soube responder
- Novos conjuntos de ramificações, de qualquer profissão
- Medições em outras placas pequenas
- Ideias para entender melhor sem gastar mais memória

Regra da casa: uma mudança entra quando mantém o acerto e reduz o trabalho, ou quando aumenta o acerto. Antes de descartar uma ideia que falhou, procuramos a causa.

## Créditos

- [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT), usado para entender frases
- [fastText](https://fasttext.cc/docs/en/crawl-vectors.html) (CC BY-SA 3.0), origem do mapa de significados
- [Qwen](https://huggingface.co/Qwen) (Apache 2.0), modelo de linguagem usado nas comparações

## Licença

Apache 2.0. Pode usar, mudar e distribuir, mantendo os avisos. Veja [LICENSE](LICENSE). Os modelos citados nos créditos têm as próprias licenças.
