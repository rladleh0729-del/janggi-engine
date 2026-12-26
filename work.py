"""어디서나 도는 장기 엔진 CPU 작업 (2026-12-13) — GitHub Actions·Kaggle·Colab 공통
  python work.py spsa  --seed K --minutes 330 [--init theta_init.json] [--r 0.01] [--nodes 60000]
  python work.py match --seed K --a default|theta.json --b fsf|default|theta.json --pairs 32 --sec 0.3
결과 → out/ (spsa: theta_K.json, match: match_K.json). 같은 일을 씨앗만 바꿔 여러 곳에 걸고 합친다.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import janggi_rules as J  # noqa: E402

LIB = os.environ.get("JG_LIB", os.path.join(HERE, "libjg.so"))
NET = os.path.join(HERE, "nets", "y1.bin")
FSF = os.environ.get("JG_FSF", os.path.join(HERE, "fsf"))
FSF_NET = os.path.join(HERE, "nets", "janggi-9991472750de.nnue")
# (번호, 이름, 기본, 최소, 최대, c=흔드는 폭) — engine/jgeng_mt.c 의 TV(번호, 기본)
P = [(0, "RFP_imp", 70, 30, 150, 10), (1, "RFP", 90, 40, 180, 12), (2, "RFP_depth", 8, 4, 12, 1),
     (3, "RAZ_base", 300, 100, 600, 40), (4, "RAZ_quad", 150, 50, 300, 20), (5, "NMP_base", 2, 1, 4, 1),
     (6, "NMP_div", 4, 2, 6, 1), (7, "PC", 200, 80, 400, 25), (8, "SING", 2, 1, 4, 1),
     (9, "SEE_cap", 100, 40, 200, 12), (10, "SEE_quiet", 30, 10, 60, 5), (11, "LMP_base", 3, 1, 8, 1),
     (12, "FUT", 120, 60, 250, 15), (13, "HP", 150, 50, 400, 25), (14, "LMR_pct", 100, 60, 150, 8),
     (15, "ASP", 40, 15, 80, 6), (16, "LMP_depth", 4, 2, 7, 1), (17, "FUT_depth", 3, 2, 6, 1)]
DEFAULT = [p[2] for p in P]
# 배운 표 손잡이(2026-12-22) — spsa --lp 1 이면 앞의 옛 숫자는 그대로 두고(c=0) 이것들만 흔듦
P_LP = [(i, n, d, d, d, 0) for i, n, d in ((18, "corr", 0), (19, "corr_lim", 100), (20, "deepcap", 0), (21, "deepcap_d", 6), (22, "soft", 100), (23, "nochk", 0), (24, "cutred", 0), (25, "grav", 1), (26, "histdiv", 8000), (27, "seesf", 1), (28, "LP_on", 1))] + [
    (29, "RT", 0, 0, 0, 0), (30, "LP_evdepth", 3, 3, 3, 0), (31, "care1", 0, 0, 500, 60), (32, "care2", 50, 0, 500, 60), (33, "care34", 90, 0, 500, 60), (34, "care56", 180, 0, 500, 60),
    (35, "care78", 240, 0, 500, 60), (36, "care9", 275, 0, 500, 60), (37, "LP_red", 100, 40, 180, 14)]
ADJ_WIN, ADJ_DRAW = int(os.environ.get("JG_ADJ_WIN", 700)), int(os.environ.get("JG_ADJ_DRAW", 25))
SETUPS = [("n", "b", "b", "n"), ("b", "n", "n", "b"), ("n", "b", "n", "b"), ("b", "n", "b", "n")]
_E = {}


class Ours:
    def __init__(self, key, theta, net=None, size=""):
        import cjang
        net = os.path.join(HERE, "nets", net) if net else NET
        lib = LIB.replace("libjg", "libjg" + size) if size else LIB     # 큰 신경망은 따로 빌드한 libjg256.so
        key = key + "_" + os.path.splitext(os.path.basename(net))[0] + size
        if key not in _E:
            p = os.path.join(tempfile.gettempdir(), f"jg_{key}_{os.getpid()}" + os.path.splitext(LIB)[1]); shutil.copy(lib, p)   # 따로 읽어 전역(치환표·숫자) 안 섞이게
            _E[key] = cjang.Engine(threads=1, nn_path=net, dll_path=p)
        self.e = _E[key]; self.th = list(theta)
        for i, v in enumerate(theta):
            self.e.d.jn_tune(i, int(v))

    def new_game(self):
        self.e.TK[:] = 0

    def move(self, board, side, hist, start, moves, nodes, sec):
        r = self.e.search(board, side, sec or 1.0, nodes=nodes if not sec else None, threads=1, history=hist)
        return r["best"], r["score"]

    def close(self):
        pass


class Fsf:
    def __init__(self):
        self.p = subprocess.Popen([FSF], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.until("uciok")
        for o in ("UCI_Variant value janggicasual", "Threads value 1", "Hash value 64", f"EvalFile value {FSF_NET}"):
            self.send("setoption name " + o)
        self.send("isready"); self.until("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, t):
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("fsf 꺼짐")
            out.append(l.strip())
            if l.startswith(t): return out

    def new_game(self):
        self.send("ucinewgame")

    def move(self, board, side, hist, start, moves, nodes, sec):
        self.send(f"position fen {start}" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go movetime {int(sec * 1000)}" if sec else f"go nodes {nodes}")
        out = self.until("bestmove"); sc = 0
        for l in reversed(out):
            t = l.split()
            if l.startswith("info") and "score" in t:
                i = t.index("score")
                sc = int(t[i + 2]) if t[i + 1] == "cp" else (30000 if int(t[i + 2]) > 0 else -30000)
                break
        try:
            return J.parse_move(out[-1].split()[1]), sc
        except Exception:  # noqa
            return None, sc

    def close(self):
        try: self.send("quit")
        except Exception: pass  # noqa


def opening(rng, plies):
    row = lambda s, up: (lambda r: r.upper() if up else r)("".join(["r", s[0], s[1], "a", "1", "a", s[2], s[3], "r"]))
    start = f"{row(rng.choice(SETUPS), False)}/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/{row(rng.choice(SETUPS), True)} w - - 0 1"
    b, s, _ = J.parse_fen(start); first = []
    for _ in range(plies):
        lm = J.legal_moves(b, s)
        if not lm: break
        m = rng.choice(lm); first.append(m); b = J.apply_move(b, *m); s = "b" if s == "w" else "w"
    return start, first


def play(pw, pb, start, first, nodes, sec):
    """한 판 → 초(w) 점수 1 / 0.5 / 0"""
    board, side, _ = J.parse_fen(start); moves = []; seen = {}; hist = []; win_st = 0; draw_st = 0; last = 0
    for p in (pw, pb): p.new_game()
    for m in first:
        board = J.apply_move(board, *m); side = "b" if side == "w" else "w"; moves.append(J.move_str(*m))
    for _ in range(200):
        k = J.to_fen(board, side).split(" - ")[0]; seen[k] = seen.get(k, 0) + 1; hist.append((board, side))
        if seen[k] >= 3:
            if J.in_check(board, side == "w"): return 1.0 if side == "w" else 0.0   # 연속 장군 반복 = 장군 친 쪽 반칙패
            return 0.5
        legal = J.legal_moves(board, side)
        if not legal: return 0.0 if side == "w" else 1.0
        mv, sc = (pw if side == "w" else pb).move(board, side, hist, start, moves, nodes, sec)
        ws = sc if side == "w" else -sc                   # 초 쪽 기준 점수
        # 일찍 끝내기(시간 절약): 두 엔진이 번갈아 6수 내내 한쪽으로 700점+ → 그쪽 승 / 80수 뒤 16수 내내 ±25 안 → 비김
        win_st = win_st + 1 if abs(ws) >= ADJ_WIN and (win_st == 0 or (ws > 0) == (last > 0)) else (1 if abs(ws) >= ADJ_WIN else 0)
        last = ws
        if win_st >= 6:
            return 1.0 if ws > 0 else 0.0
        draw_st = draw_st + 1 if abs(ws) <= ADJ_DRAW else 0
        if len(moves) >= 80 and draw_st >= 16:
            return 0.5
        if mv not in legal:
            mv = legal[0]
        board = J.apply_move(board, *mv); side = "b" if side == "w" else "w"; moves.append(J.move_str(*mv))
    return 0.5


def mk(spec, key):
    if spec == "fsf": return Fsf()
    net, size = None, ("" if isinstance(spec, str) else os.environ.get("JG_SPSA_SIZE", ""))
    if isinstance(spec, str) and "@" in spec:   # "theta.json@새신경망.bin[@256]" = 그 신경망(nets/ 안), 256 = 큰 신경망 빌드
        parts = spec.split("@"); spec, net = parts[0], parts[1]; size = parts[2] if len(parts) > 2 else ""
    th = DEFAULT if spec == "default" else [int(round(x)) for x in (json.load(open(spec))["theta"] if isinstance(spec, str) else spec)]
    return Ours(key, th, net or os.environ.get("JG_SPSA_NET") or None, size)


def pair_job(a):
    """같은 시작 판에서 선후 바꿔 두 판 → A 점수(0~2)"""
    sa, sb, seed, plies, nodes, sec = a
    rng = random.Random(seed); start, first = opening(rng, plies)
    A, B = mk(sa, "a"), mk(sb, "b")
    try:
        x = play(A, B, start, first, nodes, sec)          # A 가 초
        y = 1.0 - play(B, A, start, first, nodes, sec)    # A 가 한
    finally:
        for p in (A, B):
            if isinstance(p, Fsf): p.close()
    return x + y


def cmd_spsa(o):
    global P
    if o.lp:
        ini = json.load(open(o.init))["theta"]; P = [(p[0], p[1], ini[p[0]], ini[p[0]], ini[p[0]], 0) for p in P] + [(p[0], p[1], ini[p[0]], min(p[3], ini[p[0]]), max(p[4], ini[p[0]]), p[5]) for p in P_LP]
    os.environ["JG_SPSA_SIZE"] = o.size
    os.environ["JG_SPSA_NET"] = o.net   # 일꾼 프로세스(fork·spawn 모두)에 넘어감
    th = [float(x) for x in (json.load(open(o.init))["theta"] if o.init else DEFAULT)]
    lo = [p[3] for p in P]; hi = [p[4] for p in P]; c = [p[5] for p in P]
    rng = random.Random(1000003 * (o.seed + 1)); t0 = time.time(); k = 0; tot = 0.0
    clip = lambda i, x: min(max(x, lo[i]), hi[i])
    rnd = lambda x: int(x + rng.random())
    path = os.path.join(o.out, f"theta_{o.seed}.json")

    def save(done):
        json.dump({"pairs": k, "theta": th, "names": [p[1] for p in P], "default": DEFAULT, "seed": o.seed,
                   "r": o.r, "nodes": o.nodes, "min": (time.time() - t0) / 60, "score": tot, "done": done},
                  open(path, "w"))

    def task():
        dl = [rng.choice((-1, 1)) for _ in P]
        tp = [clip(i, rnd(th[i] + c[i] * dl[i])) for i in range(len(P))]
        tm = [clip(i, rnd(th[i] - c[i] * dl[i])) for i in range(len(P))]
        return dl, (tp, tm, rng.randrange(1 << 30), rng.randint(2, 6), o.nodes, o.tsec)

    n = os.cpu_count() or 4
    with Pool(n) as pool:
        live = [task() for _ in range(n * 2)]
        live = [(dl, pool.apply_async(pair_job, (a,))) for dl, a in live]
        while live:
            time.sleep(0.05); still = []
            for dl, h in live:
                if not h.ready(): still.append((dl, h)); continue
                try:
                    res = h.get() - 1.0          # θ+ 점수(0~2) − 1  → −1~+1
                except Exception as ex:  # noqa
                    print("오류", ex, flush=True); res = None
                if res is not None:
                    k += 1; tot += res
                    for i in range(len(P)):
                        th[i] = clip(i, th[i] + o.r * c[i] * 2 * res * dl[i])
                    if k % 100 == 0:
                        save(False); print(f"{k}쌍 {(time.time()-t0)/60:.1f}분", flush=True)
                if time.time() - t0 < o.minutes * 60:
                    dl2, a = task(); still.append((dl2, pool.apply_async(pair_job, (a,))))
            live = still
    save(True); print("끝", k, "쌍", flush=True)


def cmd_match(o):
    if "|" in o.a:                      # "갑|을" = 씨앗 짝수는 갑, 홀수는 을 (같은 기계 종류에서 반씩 비교)
        o.a = o.a.split("|")[o.seed % 2]
    rng = random.Random(7919 * (o.seed // 2 + 1)); t0 = time.time()   # 짝·홀 기계는 같은 시작 판들
    jobs = [(o.a, o.b, rng.randrange(1 << 30), rng.choice((0, 0, 1, 2)), o.nodes, o.sec) for _ in range(o.pairs)]
    res = []
    def save():                         # 한 쌍 끝날 때마다 저장 (시간 다 돼 끊겨도 결과 남음)
        json.dump({"a": o.a, "b": o.b, "pairs": o.pairs, "games": 2 * len(res), "score": sum(res), "res": res,
                   "sec": o.sec, "nodes": o.nodes, "seed": o.seed, "min": (time.time() - t0) / 60},
                  open(os.path.join(o.out, f"match_{o.seed}.json"), "w"))
    with Pool(os.cpu_count() or 4) as pool:
        for r in pool.imap(pair_job, jobs):
            res.append(r); save()
    print(f"A {sum(res)} / {2 * len(res)}", flush=True)


VAL = {"r": 13, "c": 7, "n": 5, "b": 3, "a": 3, "p": 2, "k": 0}


def vs_job(a):
    """스톡피시와 한 판(PC 앱 '엔진 대결'과 같은 규칙: 300수 · 둘 다 쉼 → 남은 말 점수, 반복 3번 비김) → 수마다 점수 · 깊이 · 시간까지 적은 기보. 2026-12-25"""
    spec, seed, us_cho, plies, sec, usec = a; rng = random.Random(seed); start, first = opening(rng, plies)
    us, fs = mk(spec, "a"), Fsf(); us.new_game(); fs.new_game(); us.e.search(*J.parse_fen(start)[:2], 0.05, threads=1); us.new_game()
    board, side, _ = J.parse_fen(start); moves = []; seen = {}; hist = []; log = []; passes = 0; how = ""; win = None
    mat = lambda w: sum(VAL[p.lower()] for p in board if p and p.isupper() == w) + (0 if w else 1.5)
    try:
        for m in first:
            board = J.apply_move(board, *m); side = "b" if side == "w" else "w"; moves.append(J.move_str(*m)); log.append(None)
        while True:
            k = J.to_fen(board, side).split(" - ")[0]; seen[k] = seen.get(k, 0) + 1; hist.append((board, side))
            if seen[k] >= 3:
                win, how = (("w" if side == "w" else "b"), "장군 반복") if J.in_check(board, side == "w") else ("d", "반복"); break
            legal = J.legal_moves(board, side)
            if not legal: win, how = ("b" if side == "w" else "w"), "외통"; break
            ev = [l[0] for l in log[-12:] if l]
            if ev and abs(ev[-1]) >= 20000: win, how = ("w" if ev[-1] > 0 else "b"), "외통 보임"; break
            if len(ev) >= 12 and (min(ev) >= 1500 or max(ev) <= -1500): win, how = ("w" if ev[-1] > 0 else "b"), "기권"; break
            if passes >= 2 or len(moves) >= 300: win, how = ("w" if mat(True) > mat(False) else "b"), ("둘 다 쉼" if passes >= 2 else "300수"); break
            t = time.perf_counter()
            if (side == "w") == us_cho:
                r = us.e.search(board, side, usec, threads=1, history=hist); mv, sc, dep = r["best"] or legal[0], r["score"], r["depth"]
            else:
                fs.send(f"position fen {start}" + (" moves " + " ".join(moves) if moves else "")); fs.send(f"go movetime {int(sec * 1000)}")
                out = fs.until("bestmove"); sc = dep = 0
                for l in reversed(out):
                    w = l.split()
                    if l.startswith("info") and "score" in w and "depth" in w:
                        i = w.index("score"); n = int(w[i + 2]); dep = int(w[w.index("depth") + 1])
                        sc = n if w[i + 1] == "cp" else (30000 - abs(n) if n > 0 else abs(n) - 30000); break
                try: mv = J.parse_move(out[-1].split()[1])
                except Exception: mv = None  # noqa
                if mv not in legal: win, how = ("w" if mat(True) > mat(False) else "b"), "스톡피시가 끝났다고 봄 " + out[-1][:30]; break
            log.append([sc if side == "w" else -sc, dep, round(time.perf_counter() - t, 2)])
            passes = passes + 1 if mv[0] == mv[1] else 0
            board = J.apply_move(board, *mv); side = "b" if side == "w" else "w"; moves.append(J.move_str(*mv))
    finally:
        fs.close()
    return {"us": "w" if us_cho else "b", "win": win, "how": how, "start": start, "nf": len(first), "moves": moves, "log": log, "mat": [mat(True), mat(False)], "sec": sec, "usec": usec, "seed": seed}


def cmd_vs(o):
    """work.py vs --a 우리엔진 --sec 1 --minutes 40 : 시간 안에 되는 만큼 스톡피시와 두고 기보를 vs_<씨앗>.json 에"""
    t0 = time.time(); rng = random.Random(104729 * (o.seed + 1)); G = []; n = os.cpu_count() or 4
    def jobs():
        while time.time() - t0 < o.minutes * 60:
            s, p = rng.randrange(1 << 30), rng.choice((0, 0, 1, 2))
            yield o.a, s, True, p, o.sec, o.tsec or o.sec
            yield o.a, s, False, p, o.sec, o.tsec or o.sec
    it = jobs()
    with Pool(n) as pool:
        run = [pool.apply_async(vs_job, (j,)) for _, j in zip(range(n), it)]
        while run:
            time.sleep(0.5)
            for r in [r for r in run if r.ready()]:
                run.remove(r)
                try: G.append(r.get())
                except Exception as e: G.append({"err": repr(e)[:300]})  # noqa
                json.dump(G, open(os.path.join(o.out, f"vs_{o.seed}.json"), "w"))
                j = next(it, None)
                if j: run.append(pool.apply_async(vs_job, (j,)))
    print("판", len(G), "오류", sum("err" in g for g in G), flush=True)


def probe_job(a):
    """중반 한 장면: 선생님이 깊게 채점한 값과 우리 · 스톡피시가 노드별로 고른 수의 손해, 바로 본 점수(신경망)를 잰다. 2026-12-26"""
    spec, (fen, played, ply, fs1, us1), deep = a; b, side, _ = J.parse_fen(fen); us, fs = mk(spec, "a"), Fsf(); val = {}
    def go(f, n, new=True):
        if new: fs.new_game()
        fs.send(f"position fen {f}"); fs.send(f"go nodes {n}"); out = fs.until("bestmove"); sc = d = 0
        for l in reversed(out):
            w = l.split()
            if l.startswith("info") and "score" in w and "depth" in w:
                i = w.index("score"); k = int(w[i + 2]); d = int(w[w.index("depth") + 1]); sc = k if w[i + 1] == "cp" else (30000 - abs(k) if k > 0 else abs(k) - 30000); break
        return out[-1].split()[1], sc, d
    def child(m):
        if m not in val: val[m] = -go(J.to_fen(J.apply_move(b, *J.parse_move(m)), "b" if side == "w" else "w"), deep)[1]
        return val[m]
    try:
        fs.send(f"position fen {fen}"); fs.send("eval"); fs.send("isready"); ev = [l for l in fs.until("readyok") if l.startswith("NNUE evaluation") and "side)" in l]
        r = {"fen": fen, "ply": ply, "played": played, "fs1": fs1, "us1": us1, "se": us.e.static_eval(b, side), "fe": (float(ev[0].split()[2]) * (1 if side == "w" else -1)) if ev else None}
        r["top"] = go(fen, deep); child(r["top"][0]); child(played)
        for n in (40000, 150000, 600000, 2400000):
            us.new_game(); us.e.d.jn_hist_clear(); q = us.e.search(b, side, 1.0, nodes=n, threads=1); m = J.move_str(*q["best"]); r[f"u{n // 1000}"] = [m, q["score"], q["depth"]]; child(m)
        for n in (20000, 75000, 300000):
            m, sc, d = go(fen, n); r[f"f{n // 1000}"] = [m, sc, d]; child(m)
        r["val"] = val
        for m in list(val)[:6]:                 # 그 수 뒤의 판을 우리 신경망이 바로 본 점수(우리 쪽 기준)
            r.setdefault("cse", {})[m] = -us.e.static_eval(J.apply_move(b, *J.parse_move(m)), "b" if side == "w" else "w")
        return r
    finally:
        fs.close()


def cmd_probe(o):
    """work.py probe --a 우리엔진 --init 장면.json --nodes 1000000 --pairs 대수(전체 기계 수)"""
    P = json.load(open(o.init))[o.seed::o.pairs]; t0 = time.time(); G = []
    with Pool(os.cpu_count() or 4) as pool:
        for r in pool.imap_unordered(probe_job, [(o.a, p, o.nodes) for p in P]):
            G.append(r); json.dump(G, open(os.path.join(o.out, f"probe_{o.seed}.json"), "w"))
            if time.time() - t0 > o.minutes * 60: pool.terminate(); break
    print("장면", len(G), flush=True)


def abl_job(a):
    """중반 한 장면을 설정(가지치기 값)마다 같은 노드로 풀고, 고른 수들을 선생님이 깊게 채점. 2026-12-26"""
    spec, (fen, ply), var, nodes, deep = a; b, side, _ = J.parse_fen(fen); us, fs = mk(spec, "a"), Fsf(); mv, val = {}, {}; base = list(us.th)
    try:
        for nm, ch in list(var.items()) + [("그대로 x2", None)]:
            for i in range(64): us.e.d.jn_tune(i, int((ch or {}).get(str(i), base[i] if i < len(base) else 0)))
            us.new_game(); us.e.d.jn_clear(); us.e.d.jn_hist_clear(); q = us.e.search(b, side, 1.0, nodes=nodes * (2 if ch is None else 1), threads=1); mv[nm] = [J.move_str(*q["best"]), q["score"], q["depth"]]
        for m in {x[0] for x in mv.values()}:
            fs.new_game(); fs.send("position fen " + J.to_fen(J.apply_move(b, *J.parse_move(m)), "b" if side == "w" else "w")); fs.send(f"go nodes {deep}"); sc = 0
            for l in reversed(fs.until("bestmove")):
                w = l.split()
                if l.startswith("info") and "score" in w: i = w.index("score"); k = int(w[i + 2]); sc = k if w[i + 1] == "cp" else (30000 - abs(k) if k > 0 else abs(k) - 30000); break
            val[m] = -sc
        return {"fen": fen, "ply": ply, "mv": mv, "val": val}
    finally:
        for i in range(64): us.e.d.jn_tune(i, int(base[i] if i < len(base) else 0))
        fs.close()


def cmd_abl(o):
    """work.py abl --a 우리엔진 --init 장면.json --nodes 400000 --pairs 전체 기계 수"""
    D = json.load(open(o.init, encoding="utf-8")); t0 = time.time(); G = []
    with Pool(os.cpu_count() or 4) as pool:
        for r in pool.imap_unordered(abl_job, [(o.a, p, D["var"], o.nodes, 600000) for p in D["pos"][o.seed::o.pairs]]):
            G.append(r)
            if len(G) % 20 == 0: json.dump(G, open(os.path.join(o.out, f"abl_{o.seed}.json"), "w"))
            if time.time() - t0 > o.minutes * 60: pool.terminate(); break
    json.dump(G, open(os.path.join(o.out, f"abl_{o.seed}.json"), "w")); print("장면", len(G), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", type=int, default=0); ap.add_argument("--size", default=""); ap.add_argument("--tsec", type=float, default=0)   # 배운 표 조율: 손잡이만 / 빌드 이름표 / 한 수 시간
    ap.add_argument("mode"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="out")
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--init", default="")
    ap.add_argument("--r", type=float, default=0.01); ap.add_argument("--nodes", type=int, default=60000)
    ap.add_argument("--a", default="default"); ap.add_argument("--b", default="fsf")
    ap.add_argument("--pairs", type=int, default=16); ap.add_argument("--sec", type=float, default=0.0)
    ap.add_argument("--net", default="")
    o = ap.parse_args(); os.makedirs(o.out, exist_ok=True)
    {"spsa": cmd_spsa, "match": cmd_match, "vs": cmd_vs, "probe": cmd_probe, "abl": cmd_abl}[o.mode](o)
