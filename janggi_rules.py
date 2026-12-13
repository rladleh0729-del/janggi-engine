"""우리 장기 규칙 + 판말(판 언어) 변환기 (2026-12-04)

칸 번호(절대): sq = (단-1)*9 + 줄,  줄 a..i = 0..8, 단 1..10 (초가 아래, 1단).
판말: 둘 차례인 쪽 시점으로 뒤집은 90칸 + [초/한] + [몇 수째 구간] = 92토큰.
수: (출발, 도착) 칸 쌍 → 번호 from*90+to (시점 칸 기준). 출발=도착은 한 수 쉼.
"""
import re

PIECES = "kabnrcp"  # 궁 사 상 마 차 포 졸 → 1..7
NAMES = {"k": "궁", "a": "사", "b": "상", "n": "마", "r": "차", "c": "포", "p": "졸"}
VOCAB = 27  # 0 빈칸, 1~7 내 말, 8~14 상대 말, 15 초, 16 한, 17~26 수 구간
SEQ = 92
MOVE_RE = re.compile(r"([a-i])(\d+)([a-i])(\d+)")


def sq(f, r):
    return r * 9 + f


def fr(s):
    return s % 9, s // 9


# ───────── FEN ↔ 판 ─────────
def parse_fen(fen):
    """→ (board[90]: '' 또는 'K'/'k' 같은 글자(대문자=초), 차례 'w'(초)/'b'(한), 몇 수째(ply))"""
    parts = fen.split()
    rows = parts[0].split("/")
    board = [""] * 90
    for i, row in enumerate(rows):  # 첫 줄 = 10단
        r = 9 - i
        f = 0
        num = ""
        for ch in row + "/":
            if ch.isdigit():
                num += ch
                continue
            if num:
                f += int(num)
                num = ""
            if ch == "/":
                break
            board[sq(f, r)] = ch
            f += 1
    side = parts[1] if len(parts) > 1 else "w"
    full = int(parts[5]) if len(parts) > 5 else 1
    ply = (full - 1) * 2 + (1 if side == "b" else 0)
    return board, side, ply


def to_fen(board, side, ply=0):
    rows = []
    for r in range(9, -1, -1):
        s, e = "", 0
        for f in range(9):
            p = board[sq(f, r)]
            if p:
                if e:
                    s += str(e); e = 0
                s += p
            else:
                e += 1
        if e:
            s += str(e)
        rows.append(s)
    return "/".join(rows) + f" {side} - - 0 {ply // 2 + 1}"


# ───────── 판말 ─────────
def persp(s, side):
    """절대 칸 → 둘 차례 시점 칸 (한 차례면 위아래 뒤집기)"""
    if side == "w":
        return s
    f, r = fr(s)
    return sq(f, 9 - r)


def encode(board, side, ply):
    """판 → 판말 92토큰"""
    toks = [0] * SEQ
    mine_upper = side == "w"
    for s in range(90):
        p = board[s]
        if not p:
            continue
        k = PIECES.index(p.lower()) + 1
        mine = p.isupper() == mine_upper
        toks[persp(s, side)] = k if mine else k + 7
    toks[90] = 15 if side == "w" else 16
    toks[91] = 17 + min(ply // 25, 9)
    return toks


def encode_fen(fen):
    return encode(*parse_fen(fen))


def parse_move(m):
    a, b, c, d = MOVE_RE.fullmatch(m).groups()
    return sq(ord(a) - 97, int(b) - 1), sq(ord(c) - 97, int(d) - 1)


def move_str(a, b):
    fa, ra = fr(a); fb, rb = fr(b)
    return f"{chr(97 + fa)}{ra + 1}{chr(97 + fb)}{rb + 1}"


def move_index(m, side):
    a, b = parse_move(m)
    return persp(a, side) * 90 + persp(b, side)


def index_move(i, side):
    a, b = divmod(i, 90)
    return move_str(persp(a, side), persp(b, side))  # 뒤집기는 자기 자신의 역


# ───────── 규칙 ─────────
PAL_CENTER = (sq(4, 1), sq(4, 8))
PAL = set()
for _r in (0, 1, 2, 7, 8, 9):
    for _f in (3, 4, 5):
        PAL.add(sq(_f, _r))
# 궁성 대각선 연결: 모서리↔가운데
PAL_DIAG = {}
for _c in PAL_CENTER:
    cf, cr = fr(_c)
    for df in (-1, 1):
        for dr in (-1, 1):
            corner = sq(cf + df, cr + dr)
            PAL_DIAG.setdefault(_c, []).append(corner)
            PAL_DIAG.setdefault(corner, []).append(_c)


def is_red(p):  # 한(소문자)
    return p.islower()


def own(p, white):
    return p and (p.isupper() == white)


def enemy(p, white):
    return p and (p.isupper() != white)


def _line(s, df, dr):
    f, r = fr(s)
    out = []
    while True:
        f += df; r += dr
        if not (0 <= f < 9 and 0 <= r < 10):
            return out
        out.append(sq(f, r))


def _diag_lines(s):
    """궁성 대각선을 따라가는 길(가운데를 지나 반대 모서리까지)"""
    lines = []
    if s not in PAL_DIAG:
        return lines
    for c in PAL_DIAG[s]:
        if c in PAL_CENTER:  # s는 모서리 → 가운데 → 반대 모서리
            cf, cr = fr(c); sf_, sr = fr(s)
            opp = sq(2 * cf - sf_, 2 * cr - sr)
            lines.append([c, opp])
        else:  # s는 가운데 → 모서리
            lines.append([c])
    return lines


def pseudo_moves(board, white):
    """자기 궁이 장군 당하는지 따지지 않은 수 목록 [(from,to)]"""
    mv = []
    for s in range(90):
        p = board[s]
        if not own(p, white):
            continue
        k = p.lower()
        f, r = fr(s)
        if k in "ka":
            for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                t = sq(f + df, r + dr) if 0 <= f + df < 9 and 0 <= r + dr < 10 else None
                if t is not None and t in PAL and _same_palace(s, t) and not own(board[t], white):
                    mv.append((s, t))
            for t in PAL_DIAG.get(s, []):
                if not own(board[t], white):
                    mv.append((s, t))
        elif k == "r":
            lines = [_line(s, df, dr) for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))] + _diag_lines(s)
            for ln in lines:
                for t in ln:
                    if not board[t]:
                        mv.append((s, t))
                    else:
                        if enemy(board[t], white):
                            mv.append((s, t))
                        break
        elif k == "c":
            lines = [_line(s, df, dr) for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1))] + _diag_lines(s)
            for ln in lines:
                screen = False
                for t in ln:
                    q = board[t]
                    if not screen:
                        if q:
                            if q.lower() == "c":
                                break
                            screen = True
                        continue
                    if not q:
                        mv.append((s, t))
                    else:
                        if enemy(q, white) and q.lower() != "c":
                            mv.append((s, t))
                        break
        elif k == "n":
            for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if not (0 <= f + df < 9 and 0 <= r + dr < 10) or board[sq(f + df, r + dr)]:
                    continue
                for ef, er in ((dr, df), (-dr, -df)):
                    tf, tr = f + df + df + ef, r + dr + dr + er
                    if 0 <= tf < 9 and 0 <= tr < 10 and not own(board[sq(tf, tr)], white):
                        mv.append((s, sq(tf, tr)))
        elif k == "b":
            for df, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if not (0 <= f + df < 9 and 0 <= r + dr < 10) or board[sq(f + df, r + dr)]:
                    continue
                for ef, er in ((dr, df), (-dr, -df)):
                    m1f, m1r = f + df + df + ef, r + dr + dr + er
                    tf, tr = f + df + 2 * (df + ef), r + dr + 2 * (dr + er)
                    if not (0 <= tf < 9 and 0 <= tr < 10):
                        continue
                    if board[sq(m1f, m1r)]:
                        continue
                    if not own(board[sq(tf, tr)], white):
                        mv.append((s, sq(tf, tr)))
        elif k == "p":
            fwd = 1 if white else -1
            for df, dr in ((0, fwd), (1, 0), (-1, 0)):
                tf, tr = f + df, r + dr
                if 0 <= tf < 9 and 0 <= tr < 10 and not own(board[sq(tf, tr)], white):
                    mv.append((s, sq(tf, tr)))
            for t in PAL_DIAG.get(s, []):  # 상대 궁성 안에서 앞쪽 대각선
                if (fr(t)[1] - r) == fwd and not own(board[t], white):
                    mv.append((s, t))
    return mv


def _same_palace(a, b):
    return (fr(a)[1] <= 2) == (fr(b)[1] <= 2)


def king_sq(board, white):
    k = "K" if white else "k"
    for s in range(90):
        if board[s] == k:
            return s
    return None


def in_check(board, white):
    ks = king_sq(board, white)
    if ks is None:
        return True
    return any(t == ks for _, t in pseudo_moves(board, not white))


BIKJANG = False  # 2026-12-06 사용자: "빅장은 다 빼자" — 궁이 마주 봐도 아무 일 없음(스톡피시 janggicasual 과 같게)


def bikjang(board):
    """두 궁이 같은 줄에서 사이에 아무것도 없이 마주 보나 (BIKJANG=False 면 항상 False = 빅장 규칙 없음)"""
    if not BIKJANG:
        return False
    a, b = king_sq(board, True), king_sq(board, False)
    if a is None or b is None or fr(a)[0] != fr(b)[0]:
        return False
    f = fr(a)[0]
    lo, hi = sorted((fr(a)[1], fr(b)[1]))
    return all(not board[sq(f, r)] for r in range(lo + 1, hi))


def legal_moves(board, side):
    """합법 수 [(from,to)] — 자기 궁이 장군 상태로 남는 수 제외. 장군이 아니면 쉼(궁 자리→궁 자리) 포함.
    빅장 상태면 빅장을 푸는 수와 쉼만 된다(선생님 규칙과 같음)"""
    white = side == "w"
    bik = bikjang(board)
    out = []
    for a, b in pseudo_moves(board, white):
        cap = board[b]
        board[b] = board[a]; board[a] = ""
        ok = not in_check(board, white) and not (bik and bikjang(board))
        board[a] = board[b]; board[b] = cap
        if ok:
            out.append((a, b))
    if bik or not in_check(board, white):  # 빅장이면 장군이어도 쉼 가능(선생님 규칙)
        ks = king_sq(board, white)
        out.append((ks, ks))
    return out


def apply_move(board, a, b):
    nb = list(board)
    if a != b:
        nb[b] = nb[a]; nb[a] = ""
    return nb
