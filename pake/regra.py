"""Regra do dono: escreve a 1104 MHz e so desce quando o calor se mantem. Numeros iguais aos da Thermal V2."""
LEVELS = (720000, 936000, 1008000, 1104000)


def target(t):
    if t >= 67: return 720000
    if t >= 66.5: return 936000
    if t >= 65.5: return 1008000
    return 1104000


class Policy:
    def __init__(self, start=1104000, now=0):
        if start not in LEVELS: raise ValueError('start')
        self.current = start; self.last_change = now; self.cool_since = None

    def tick(self, t, now):
        wanted = target(t)
        if wanted < self.current:
            self.current = wanted; self.last_change = now; self.cool_since = None
        elif wanted > self.current:
            next_freq = LEVELS[LEVELS.index(self.current) + 1]
            # 2 graus de folga e 8 segundos seguidos de leitura fria antes de subir
            if target(t + 2) >= next_freq:
                if self.cool_since is None: self.cool_since = now
                if now - self.cool_since >= 8 and now - self.last_change >= 8:
                    self.current = next_freq; self.last_change = now; self.cool_since = None
            else: self.cool_since = None
        else: self.cool_since = None
        return self.current
