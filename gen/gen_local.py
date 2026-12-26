"""선생님 데이터 만들기 — Modal 없이 아무 컴퓨터에서 (Kaggle CPU 세션·PC)
python gen_local.py --fsf 선생님실행파일 --out 폴더 --hours 11 [--workers 4 --nodes 20000 --seed 1]
- fs_modal.py 의 _worker 와 같은 방식(처음 10수 30%·뒤 5% 무작위, 정답은 항상 선생님 수, 외통 보이면 4수 뒤 끝, 250수 제한)
- 일꾼마다 폴더/w<번호>.jsonl 에 판이 끝날 때마다 덧붙임 → 중간에 꺼져도 그때까지 것은 남음
- 시간 한도가 되면 스스로 멈춤
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from multiprocessing import Process


class Engine:
    def __init__(self, path, hash_mb=16, variant="janggicasual", evalfile=None):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        self.send(f"setoption name UCI_Variant value {variant}")
        self.send("setoption name Threads value 1")
        self.send(f"setoption name Hash value {hash_mb}")
        if evalfile:  # 2026-12-12: 장기 NNUE 선생님(손 평가는 묶임을 모름)
            self.send(f"setoption name EvalFile value {evalfile}")
            self.send("isready"); self.wait("readyok")
            self.send("position startpos"); self.send("go depth 1")
            chk = self.wait("bestmove")
            if not any("NNUE evaluation using" in l for l in chk):  # 신경망이 안 켜지면 손 평가로 몰래 돌지 않게 멈춤
                raise RuntimeError("장기 NNUE 가 안 켜짐: " + " / ".join(l for l in chk if "info string" in l))
        self.send("isready"); self.wait("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def wait(self, token):
        lines = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("선생님 프로그램이 꺼짐")
            l = l.strip()
            lines.append(l)
            if l.startswith(token):
                return lines

    def go(self, fen, limit):
        self.send(f"position fen {fen}")
        self.send(f"go {limit}")
        return self.wait("bestmove")


class OurEngine:
    """2026-12-16 우리 엔진(libjg) — '우리가 두고 선생님이 채점' 데이터용. 두는 수만 정하고 정답·점수는 늘 선생님 것"""
    def __init__(self, lib, net, theta, w):
        import shutil, tempfile
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, root)
        import cjang
        import janggi_rules as J
        self.J = J
        tmp = os.path.join(tempfile.gettempdir(), f"jg_gen_{os.getpid()}_{w}" + os.path.splitext(lib)[1])
        shutil.copy(lib, tmp)  # 일꾼마다 따로 읽어 치환표가 안 섞이게
        self.e = cjang.Engine(threads=1, nn_path=net, dll_path=tmp)
        for i, v in enumerate(theta):
            self.e.d.jn_tune(i, int(v))

    def new_game(self):
        self.e.TK[:] = 0

    def move(self, fen, hist, nodes):
        J = self.J
        b, side, _ = J.parse_fen(fen)
        r = self.e.search(b, side, 1.0, nodes=nodes, threads=1, history=hist)
        return J.move_str(*r["best"]) if r["best"] else None


SETUPS = [("n", "b", "b", "n"), ("b", "n", "n", "b"), ("n", "b", "n", "b"), ("b", "n", "b", "n")]


def random_start(rng):
    def row(s, up):
        r = "".join(["r", s[0], s[1], "a", "1", "a", s[2], s[3], "r"])
        return r.upper() if up else r
    return f"{row(rng.choice(SETUPS), False)}/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/{row(rng.choice(SETUPS), True)} w - - 0 1"


def parse_score(lines):
    for l in reversed(lines):
        if " score " in l:
            t = l.split()
            i = t.index("score")
            if t[i + 1] == "cp":
                return int(t[i + 2])
            n = int(t[i + 2])
            return 30000 - abs(n) if n > 0 else -(30000 - abs(n))
    return 0


class _OurRules:
    """pyffish 가 안 깔리는 곳(Kaggle GPU 이미지 Python 3.13 등)에서 쓰는 대용 — 우리 규칙(janggi_rules.py, pyffish와 일치 확인)"""
    def __init__(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import janggi_rules as J
        self.J = J

    def get_fen(self, _v, fen, moves):
        J = self.J
        b, side, ply = J.parse_fen(fen)
        for m in moves:
            a, c = J.parse_move(m)
            b = J.apply_move(b, a, c)
            side = "b" if side == "w" else "w"
            ply += 1
        return J.to_fen(b, side, ply)

    def legal_moves(self, _v, fen, _m):
        J = self.J
        b, side, _ = J.parse_fen(fen)
        return [J.move_str(a, c) for a, c in J.legal_moves(b, side)]

    def is_optional_game_end(self, *_):
        return False, 0


def _rules():
    try:
        import pyffish as sf
        return sf
    except Exception:  # noqa
        return _OurRules()


def worker(w, a, deadline):
    sf = _rules()
    rng = random.Random(a.seed * 1000 + w)
    e = Engine(a.fsf, variant=a.variant, evalfile=a.evalfile)
    ours = OurEngine(a.ours, a.ours_net, json.load(open(a.ours_theta))["theta"], w) if a.ours else None
    path = os.path.join(a.out, f"s{a.seed}_w{w}" + ("_ours" if ours else "") + ".jsonl")
    games = rows_n = 0
    while time.time() < deadline:
        fen = random_start(rng)
        e.send("ucinewgame")
        rows, last, mate_left = [], None, None
        mine = rng.choice(("w", "b", "wb")) if ours else ""   # 우리 엔진이 둘 쪽: 초·한·양쪽
        hist = []
        rp = set(rng.sample(range(8), rng.choice((2, 2, 3)))) if ours else ()   # 2026-12-26: 처음 8수 중 2~3수는 꼭 무작위(확률로만 하면 6판 중 1판이 똑같은 판이 됨)
        if ours:
            ours.new_game()
        for ply in range(250):
            if last:
                try:
                    fen = sf.get_fen(a.variant, fen, [last])
                except Exception:  # noqa
                    break
            legal = sf.legal_moves(a.variant, fen, [])
            if not legal or sf.is_optional_game_end(a.variant, fen, [])[0]:
                break
            out = e.go(fen, f"nodes {a.nodes}")
            bm = out[-1].split()[1]
            if bm not in legal:
                break
            cp = parse_score(out)
            rnd = ply in rp if ours else rng.random() < (0.3 if ply < 10 else 0.05)
            last = rng.choice(legal) if rnd else bm
            if ours:
                b_, s_, _ = ours.J.parse_fen(fen)
                hist.append((b_, s_))
                if not rnd and s_ in mine:
                    om = ours.move(fen, hist, a.ours_nodes)
                    if om in legal:
                        last = om
            rows.append((fen, bm, cp, ply, int(rnd)))
            if abs(cp) >= 29000:
                mate_left = mate_left - 1 if mate_left is not None else 4
                if mate_left <= 0:
                    break
        with open(path, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        games += 1
        rows_n += len(rows)
        if w == 0 and games % 20 == 0:
            print(f"{time.strftime('%H:%M')} 일꾼0: 판 {games} · 국면 {rows_n:,} (전체 약 {rows_n * a.workers:,})", flush=True)
    e.send("quit")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fsf", required=True)
    ap.add_argument("--out", default="gen_out")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--evalfile", default=None)  # 장기 NNUE 파일(이름이 janggi 로 시작해야 함)
    ap.add_argument("--ours", default=None)          # 우리 엔진 라이브러리(libjg.so/jgeng.dll) — 주면 '우리가 두고 선생님이 채점'
    ap.add_argument("--ours_net", default=None)
    ap.add_argument("--ours_theta", default=None)
    ap.add_argument("--ours_nodes", type=int, default=30000)
    ap.add_argument("--variant", default="janggicasual")  # 2026-12-07: 빅장 없는 규칙(앱·엔진과 같게)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    print(f"일꾼 {a.workers}개 · {a.hours}시간 · 한 수 {a.nodes}노드 · 규칙 {a.variant} → {a.out}", flush=True)
    ps = [Process(target=worker, args=(w, a, deadline)) for w in range(a.workers)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    n = sum(sum(1 for _ in open(os.path.join(a.out, f))) for f in os.listdir(a.out) if f.endswith(".jsonl"))
    print(f"끝: 국면 {n:,}개", flush=True)
    sys.exit(0)
