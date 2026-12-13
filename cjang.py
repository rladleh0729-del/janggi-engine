"""C 엔진(janggi-web/mt/jgeng_mt.c → jgnative.c → jgeng.dll) 을 파이썬에서 쓰기 (2026-12-12)
fastjang_y.Engine 과 같은 모양: Engine().search(board, side_ch, seconds, prior, nodes=, threads=, history=) → dict
신경망: 기본은 fastjang_y 와 같은 big/nnue/nnue.npz (JANGGI_NNUE 로 바꿈, .bin 도 됨)
"""
import ctypes
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DLL_PATH = os.environ.get("JANGGI_CDLL", os.path.join(HERE, "native", "jgeng.dll" if sys.platform == "win32" else "libjgeng.so"))
NN_PATH = os.environ.get("JANGGI_NNUE", os.path.join(HERE, "big", "nnue", "nnue.npz"))
MATE = 30000
PIECES = "kabnrcp"  # 궁 사 상 마 차 포 졸 → 1~7
CODE = {c: i + 1 for i, c in enumerate(PIECES)}

_i8p = ctypes.POINTER(ctypes.c_int8)
_i32p = ctypes.POINTER(ctypes.c_int32)


def _load_dll(path):
    d = ctypes.CDLL(path)
    d.jn_search.argtypes = [_i8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32p, ctypes.c_int, _i32p]
    d.jn_nn.restype = ctypes.POINTER(ctypes.c_float)
    d.jn_hist_add.argtypes = [_i8p, ctypes.c_int]
    d.jn_legal.argtypes = [_i8p, ctypes.c_int, _i32p]
    d.jn_static_eval.argtypes = [_i8p, ctypes.c_int]
    return d


def nn_flat(path):
    """신경망 → C 엔진 순서(ft, fb, l1.w, l1.b, l2.w, l2.b, out.w, out.b) float32 한 줄"""
    if path.endswith(".bin"):
        return np.fromfile(path, np.float32)
    z = np.load(path)
    return np.concatenate([z["ft.weight"].ravel(), z["fb"], z["l1.weight"].ravel(), z["l1.bias"],
                           z["l2.weight"].ravel(), z["l2.bias"], z["out.weight"].ravel(), z["out.bias"]]).astype(np.float32)


def to_arr(board):
    b = np.zeros(90, np.int8)
    for s, p in enumerate(board):
        if p:
            b[s] = CODE[p.lower()] * (1 if p.isupper() else -1)
    return b


class _Clear:
    def __init__(self, d):
        self.d = d

    def __setitem__(self, k, v):
        self.d.jn_clear()


class Engine:
    def __init__(self, threads=None, nn_path=NN_PATH, dll_path=DLL_PATH):
        self.d = _load_dll(dll_path)
        self.threads = min(threads or os.cpu_count() or 4, 8)
        w = nn_flat(nn_path)
        n = self.d.jn_nn_total()
        if w.size != n:
            raise ValueError(f"신경망 크기 {w.size} ≠ 엔진 {n} (L1 {self.d.jn_l1()})")
        ctypes.memmove(self.d.jn_nn(), w.ctypes.data, w.nbytes)
        self.d.jn_clear()  # 정수판 가중치 다시 만들게 함
        self.out = (ctypes.c_int32 * 8)()
        self.prior = np.zeros(8100, np.int32)
        self.stop = np.zeros(1, np.int64)  # fastjang_y 와 같은 모양(멈춤은 시간 한도로)
        self.TK = _Clear(self.d)  # e.TK[:] = 0 → 치환표 비우기(fastjang_y 와 같은 쓰임)

    def search(self, board, side_ch, seconds=1.0, prior=None, max_depth=40, nodes=None, threads=None, history=None):
        b = to_arr(board)
        side = 1 if side_ch == "w" else -1
        self.d.jn_hist_clear()
        for hb, hs in (history or [])[-512:]:
            hb8 = to_arr(hb)
            self.d.jn_hist_add(hb8.ctypes.data_as(_i8p), 1 if hs == "w" else -1)
        pp = None
        if prior:
            self.prior[:] = 0
            for (a, c), p in prior.items():
                self.prior[a * 90 + c] = 1 + int(p * 1e6)
            pp = self.prior.ctypes.data_as(_i32p)
        nt = 1 if nodes else (threads or self.threads)
        t0 = time.perf_counter()
        self.d.jn_search(b.ctypes.data_as(_i8p), side, 0 if nodes else max(1, int(seconds * 1000)), int(nodes or 0), pp, nt, self.out)
        el = time.perf_counter() - t0
        o = list(self.out)
        best = divmod(o[0], 90) if o[0] >= 0 else None
        return dict(best=best, score=o[1], depth=o[2], nodes=o[5], nps=o[5] / max(el, 1e-6), sec=el, threads=nt)

    def probe(self, r, move, thr, depth):
        """바로 앞 search 판에서 move 를 두면 점수가 thr 이상인가"""
        a, c = move
        return bool(self.d.jn_probe(a * 90 + c, int(thr), int(depth)))

    def static_eval(self, board, side_ch):
        b = to_arr(board)
        return self.d.jn_static_eval(b.ctypes.data_as(_i8p), 1 if side_ch == "w" else -1)


_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


def legal(board, side_ch):
    e = engine()
    b = to_arr(board)
    out = (ctypes.c_int32 * 192)()
    n = e.d.jn_legal(b.ctypes.data_as(_i8p), 1 if side_ch == "w" else -1, out)
    return sorted(divmod(int(out[i]), 90) for i in range(n))


START = "rnba1abnr/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR w - - 0 1"
