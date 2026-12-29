#!/usr/bin/env python3
"""Governo da box: frequencia ligada a temperatura, como o dono encontrou.

Escrever texto (IA de conversa): teto de 1104 MHz, descendo a 1008, 936 e 720 conforme o calor.
Arte e leitura: frequencia livre, e so entram na regra se passarem de 72 C.
Parado: devolve a frequencia original quando a placa esfria a 60 C. A protecao do proprio Linux continua valendo.
"""
import json, os, signal, sys, time
from pathlib import Path
from regra import LEVELS, Policy

FREE, HOT, RELEASE, STEP = 1416000, 72, 60, .5
STATE = Path('/run/palight-governo/estado.json')


class Board:
    def __init__(self, root='/'):
        self.root = Path(root); self.cpu = self.root / 'sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq'

    def temp(self):
        v = []
        for p in self.root.glob('sys/class/thermal/thermal_zone*/temp'):
            try: v.append(int(p.read_text()) / 1000)
            except (OSError, ValueError): pass
        v = [x for x in v if -5 <= x <= 125]
        if not v: raise RuntimeError('sem sensor de temperatura')
        return max(v)

    def get(self): return int(self.cpu.read_text())

    def set(self, khz):
        if self.get() != khz: self.cpu.write_text(str(khz))

    def work(self):
        """Segundos de processador ja gastos por tipo de trabalho."""
        text = other = 0.0; hz = os.sysconf('SC_CLK_TCK')
        for p in self.root.glob('proc/[0-9]*'):
            try:
                args = (p / 'cmdline').read_bytes().split(b'\0'); name = args[0].rsplit(b'/', 1)[-1]
                writer = name == b'llama-server' and b'--mmproj' not in args
                if not writer and name != b'llama-server' and not any(a.endswith(b'palight_arte.py') for a in args[:5]): continue
                f = (p / 'stat').read_text().rsplit(')', 1)[1].split(); used = (int(f[11]) + int(f[12])) / hz
            except (OSError, ValueError, IndexError): continue
            if writer: text += used
            else: other += used
        return text, other


class Governor:
    def __init__(self, board, now):
        self.b = board; self.policy = None; self.before = board.work(); self.at = now; self.busy = {'texto': -99, 'arte': -99}; self.mode = 'livre'

    def tick(self, now):
        t = self.b.temp(); w = self.b.work(); dt = max(now - self.at, .01)
        for i, k in enumerate(('texto', 'arte')):
            if (w[i] - self.before[i]) / dt >= .5: self.busy[k] = now
        self.before, self.at = w, now; text = now - self.busy['texto'] <= 2; art = now - self.busy['arte'] <= 2
        if text or (art and (t >= HOT or self.policy)):
            if self.policy is None: self.policy = Policy(now=now)
            self.b.set(self.policy.tick(t, now)); self.mode = 'texto' if text else 'arte-quente'
        elif self.policy and t > RELEASE and not art: self.mode = 'esfriando'
        else:
            self.policy = None; self.b.set(FREE); self.mode = 'arte' if art else 'livre'
        return t


def main():
    b = Board(); g = Governor(b, time.monotonic()); last = None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        while True:
            t = g.tick(time.monotonic()); now = (g.mode, b.get())
            if now != last:
                print(f'{now[0]} teto {now[1] // 1000} MHz a {t:.1f} C', flush=True); last = now
                try: STATE.write_text(json.dumps({'modo': now[0], 'teto_mhz': now[1] // 1000, 'temperatura': round(t, 1)}))
                except OSError: pass
            time.sleep(STEP)
    finally:
        b.set(FREE if b.temp() <= RELEASE else LEVELS[0])


if __name__ == '__main__': main()
