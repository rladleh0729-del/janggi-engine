/* 장기 빠른 수 읽기 엔진 (폰용 C, 2026-12-06)
 * PC janggi-ai/fastjang.py(알파베타·PVS·치환표·정지 탐색·널 무브·LMR·장군 연장·킬러·히스토리)를 그대로 옮김.
 * 표(말이 갈 칸·점수·해시)는 tools/export_eng.py 가 fastjang 에서 뽑은 jgtables.h — 규칙·점수가 PC와 같아요.
 * 판: 90칸(r*9+f), 초 +1~+7 / 한 -1~-7 (궁 사 상 마 차 포 졸), 수 = from*90+to, 쉼 = 궁자리*90+궁자리
 */
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "jgtables.h"
#include "learned.h"   /* 2026-12-22 배운 표(늦은 수 버리기 · 줄이기, 그만 읽기) — scratch_v/dbg/mkheader.py 가 만듦 */

#define MATE 30000
#define INF 32000
#define MAXPLY 64
/* 조율용 숫자(2026-12-13 SPSA): TUNABLE 빌드에서만 바깥에서 바꿈, 아니면 기본값 그대로 */
#ifdef TUNABLE
int TUNE[64], TUNE_SET[64];
#define TV(i, d) (TUNE_SET[i] ? TUNE[i] : (d))
#else
#ifdef TUNED   /* 2026-12-14 GitHub SPSA 4만 쌍 조율값(theta_avg) — 최신 FSF 상대 8.3%→10.3% */
static const int TUNED_V[64] = {64, 99, 8, 301, 152, 3, 4, 211, 3, 114, 31, 3, 118, 139, 99, 18, 5, 3, 0, 100, 0, 6, 100, 0, 0, 1, 8000, 1};   /* 28번부터는 배운 표(0 = 끔) */
#define TV(i, d) (TUNED_V[i])
#else
#define TV(i, d) (d)
#endif
#endif
#define MAXMV 192
#ifndef TT_BITS
#define TT_BITS 20
#endif
#define TT_SIZE (1u << TT_BITS)
#define TT_MASK ((uint64_t)(TT_SIZE - 1))

/* ── 여러 일꾼판(2026-12-07): 치환표·신경망 가중치만 같이 쓰고, 나머지는 일꾼마다 따로(TS) ── */
static uint64_t TK[TT_SIZE], TD[TT_SIZE];   /* 같이 씀(키^데이터 검사라 동시에 써도 깨진 칸은 버려짐) */
#ifndef NN_L1
#define NN_L1 128
#endif
#define EC_BITS 18
#ifndef NT_MAX
#define NT_MAX 8
#endif
struct TS {
    int16_t ACC_[MAXPLY + 2][2][NN_L1] __attribute__((aligned(16)));
    int32_t ROOT_[8100];
    int MV_[MAXPLY][MAXMV];
    int32_t MS_[MAXPLY][MAXMV];
    uint64_t PATH_[MAXPLY + 2];
    int KIL_[MAXPLY][2];
    int64_t HIS_[90][90];
    int64_t CNT_[8];          /* cnt: 0 판 수, 1 멈춤, 2 판 수 한도, 3 맨 앞 최선 수, 4 그 점수 */
    double DEADLINE_;         /* 0 이면 시간 제한 없음 */
    int CK_[MAXPLY + 2];
    int SEV_[MAXPLY + 2];     /* 칸별 정적 평가(장군이면 NOSEV) — improving 판정 */
    int PREVP_[MAXPLY + 2], PREVM_[MAXPLY + 2];   /* 칸마다 둔 말·수(반박 수 기록용, 쉼·널은 말 0) */
    int CMV_[15][90];         /* 반박 수: 상대가 (말, 도착 칸)으로 두면 막아 낸 수 */
    int CAPH_[15][90][8];     /* 잡는 수 기록: (잡는 말, 칸, 잡힌 말 종류) */
    uint64_t ECK_[1u << EC_BITS];
    int ECV_[1u << EC_BITS];
    int8_t B0_[90];
    int KS0_[2], SIDE0_, EV0_;
    uint64_t KEY0_;
    double NPS_;
    int helper, gen;          /* 도우미면 gen 판이 끝나면(DONE_GEN>=gen) 멈춤 */
    int8_t WB_[90];
    int WOUT_[8];
    int WMOVES_[MAXMV];
    int32_t WPRIOR_[8100];
    int EXCL_[MAXPLY + 2];
    int CUTN_[MAXPLY + 2];   /* 컷 노드 표시(2026-12-16 실험) */   /* 싱귤러 시험 중 빼는 수(0=없음, 수+1) */
};
static struct TS TPOOL[NT_MAX];
static __thread struct TS *T;
static int DONE_GEN = 0;      /* 같이 씀: 본 일꾼이 끝낸 판 번호 */
#define ROOT (T->ROOT_)
#define MV (T->MV_)
#define MS (T->MS_)
#define PATH (T->PATH_)
#define KIL (T->KIL_)
#define HIS (T->HIS_)
#define CNT (T->CNT_)
#define DEADLINE (T->DEADLINE_)
#define ACC (T->ACC_)
#define CK (T->CK_)
#define SEV (T->SEV_)
#define NOSEV (-99999)
#ifndef F_QTT
#define F_QTT 0
#endif
#ifndef F_ASP
#define F_ASP 0
#endif
#ifndef F_IIR
#define F_IIR 0
#endif
#ifndef F_IMP
#define F_IMP 0
#endif
#ifndef F_CM
#define F_CM 0
#endif
#ifndef F_HM
#define F_HM 0
#endif
#ifndef F_CAPH
#define F_CAPH 0
#endif
#ifndef F_SEE
#define F_SEE 0       /* 잡고 잡히기 미리 계산(손해 잡기·말 내주는 수 버림, 수 순서) */
#endif
#ifndef F_CONT
#define F_CONT 0      /* 연속 기록: 앞 수(상대·내 수) 다음에 좋았던 수 */
#endif
#ifndef F_SING
#define F_SING 0      /* 싱귤러 확장: 기억표 수 하나만 좋으면 그 수를 한 수 더 읽음 */
#endif
/* ── 가지치기 강화(2026-12-10), 하나씩 시험 ── */
#ifndef P_RAZ
#define P_RAZ 0       /* 레이저링: 크게 밀리는 얕은 마디는 잡기만 보고 끝 */
#endif
#ifndef P_RFP
#define P_RFP 0       /* 되돌림 가지치기 깊이 8까지, 나아지는 중이면 여유 줄임 */
#endif
#ifndef P_NMP
#define P_NMP 0       /* 널 무브: 점수가 크게 앞설수록 더 많이 줄임 */
#endif
#ifndef P_PC
#define P_PC 0        /* 프로브컷: 좋은 잡기가 얕게 읽어도 beta+200 넘으면 끊기 */
#endif
#ifndef P_LMRH
#define P_LMRH 0      /* 줄여 읽기: 기록 나쁜 수는 더, 나아지지 않는 마디는 더 줄임 */
#endif
#ifndef P_FUT
#define P_FUT 0       /* 헛수 가지치기·늦은 수 버리기를 깊이 6까지 */
#endif
#ifndef P_FUTM
#define P_FUTM 0      /* 헛수 버리기만 깊이 5까지, 여유 150+120·깊이(순하게) */
#endif
#ifndef P_LMP5
#define P_LMP5 0      /* 늦은 수 버리기만 깊이 5까지(공식은 그대로) */
#endif
#ifndef P_LMPI
#define P_LMPI 0      /* 늦은 수 버리기: 안 나아지는 마디는 2/3만 봄(깊이 4까지) */
#endif
#ifndef P_NMPA
#define P_NMPA 0      /* 널 무브: 원래 + 앞선 만큼 조금 더(최대 +2) */
#endif
#ifndef P_NMPB
#define P_NMPB 0      /* 널 무브: 3 + 깊이/4 */
#endif
#ifndef P_KS
#define P_KS 0        /* 2026-12-10 장기 국면별: 궁 둘레에 적 말이 몰리면 가지치기 약하게 */
#endif
#ifndef KS_T
#define KS_T 4        /* 궁 위험 점수 문턱(차3 포2 마2 졸·상1, 궁과 같은 줄 포 +2) */
#endif
#ifndef KS_MILD
#define KS_MILD 0     /* 1: 궁 위험이어도 가지치기는 그대로, 줄여 읽기·널 무브만 1 덜 줄임 */
#endif
#ifndef P_MT
#define P_MT 0        /* 널 무브가 외통을 보이면(위협) 그 마디는 수 버리기 끄고 덜 줄임 */
#endif
#ifndef P_PHS
#define P_PHS 0       /* 국면 단계: 말 많은 초반은 늦은 수 더 버림, 말 10개 이하 종반은 버리기 끔 */
#endif
#ifndef P_ROOT
#define P_ROOT 0      /* 루트 줄여 읽기 약하게: 1 = 루트는 안 줄임, 2 = 절반만 (2026-12-13 묶임 국면 e4e5 놓침) */
#endif
#ifndef P_SCR
#define P_SCR 0       /* 2026-12-21 장기 전용: 포 받침 · 마 · 상 멱을 바꿔 새로 노리거나 막는 조용한 수는 덜 버리고 덜 줄임 */
#endif
#ifndef P_HP
#define P_HP 0        /* 기록 가지치기: 얕은 곳에서 기록이 아주 나쁜 조용한 수 버림 */
#endif
#define PREVP (T->PREVP_)
#define PREVM (T->PREVM_)
#define CMV (T->CMV_)
#define CAPH (T->CAPH_)
#define EXCL (T->EXCL_)
#define CUTN (T->CUTN_)
static inline void hgrav16(int16_t *v, int bonus) {
    int x = *v, ab = bonus < 0 ? -bonus : bonus;
    x += bonus - x * ab / 16384;
    *v = (int16_t)(x > 16000 ? 16000 : (x < -16000 ? -16000 : x));
}
static inline void hgrav64(int64_t *v, int bonus) {
    int ab = bonus < 0 ? -bonus : bonus;
    *v += bonus - *v * ab / 16384;
}
static inline void hgrav(int *v, int bonus) {
    int ab = bonus < 0 ? -bonus : bonus;
    *v += bonus - (int)((int64_t)*v * ab / 16384);
}
#define ECK (T->ECK_)
#define ECV (T->ECV_)
#define B0 (T->B0_)
#define KS0 (T->KS0_)
#define SIDE0 (T->SIDE0_)
#define EV0 (T->EV0_)
#define KEY0 (T->KEY0_)
#define NPS (T->NPS_)

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static inline int iabs(int x) { return x < 0 ? -x : x; }

static int attacked(const int8_t *board, int s, int by) {
    for (int d = 0; d < NDIR[s]; d++) {
        int screen = 0;
        for (int i = 0; i < RAYN[s][d]; i++) {
            int q = board[RAYS[s][d][i]];
            if (q == 0) continue;
            if (!screen) {
                if (q == by * 5) return 1;
                if (q == 6 || q == -6) break;
                screen = 1;
            } else {
                if (q == by * 6) return 1;
                break;
            }
        }
    }
    for (int i = 0; i < NRVN[s]; i++)
        if (board[NRV[s][i][0]] == by * 4 && board[NRV[s][i][1]] == 0) return 1;
    for (int i = 0; i < ERVN[s]; i++)
        if (board[ERV[s][i][0]] == by * 3 && board[ERV[s][i][1]] == 0 && board[ERV[s][i][2]] == 0) return 1;
    int ci = by == 1 ? 0 : 1;
    for (int i = 0; i < PRVN[ci][s]; i++)
        if (board[PRV[ci][s][i]] == by * 7) return 1;
    for (int i = 0; i < KAN[s]; i++) {
        int q = board[KA[s][i]];
        if (q == by || q == by * 2) return 1;
    }
    return 0;
}

/* SEE 용 말 값(궁은 크게) */
static const int VV[8] = {0, 5000, 150, 150, 250, 650, 350, 100};
/* s 칸을 by 편이 잡을 수 있는 가장 싼 말의 칸(-1 없음), *v = 그 말 값 */
static int least_att(const int8_t *b, int s, int by, int *v) {
    int ci = by == 1 ? 0 : 1;
    for (int i = 0; i < PRVN[ci][s]; i++)
        if (b[PRV[ci][s][i]] == by * 7) { *v = 100; return PRV[ci][s][i]; }
    int best = -1, bv = 1 << 30;
    for (int i = 0; i < KAN[s]; i++) {
        int q = b[KA[s][i]];
        if (q == by * 2) { *v = 150; return KA[s][i]; }
        if (q == by && bv > 5000) { best = KA[s][i]; bv = 5000; }
    }
    for (int i = 0; i < ERVN[s]; i++)
        if (b[ERV[s][i][0]] == by * 3 && b[ERV[s][i][1]] == 0 && b[ERV[s][i][2]] == 0) { *v = 150; return ERV[s][i][0]; }
    for (int i = 0; i < NRVN[s]; i++)
        if (b[NRV[s][i][0]] == by * 4 && b[NRV[s][i][1]] == 0) { *v = 250; return NRV[s][i][0]; }
    int tc = b[s] == 6 || b[s] == -6;   /* 포는 포를 못 잡음 */
    for (int d = 0; d < NDIR[s]; d++) {
        int screen = 0;
        for (int i = 0; i < RAYN[s][d]; i++) {
            int sq = RAYS[s][d][i], q = b[sq];
            if (q == 0) continue;
            if (!screen) {
                if (q == by * 5) { if (bv > 650) { best = sq; bv = 650; } break; }
                if (q == 6 || q == -6) break;
                screen = 1;
            } else {
                if (q == by * 6 && !tc && bv > 350) { best = sq; bv = 350; }
                break;
            }
        }
    }
    *v = bv;
    return best;
}
/* 수 m(잡기·조용한 수 모두)을 두고 그 칸에서 서로 잡고 잡히면 얻는 값(졸=100). 묶임·궁 안전은 안 봄 */
static int see(const int8_t *board, int m) {
    int8_t b[90];
    memcpy(b, board, 90);
    int a = m / 90, s = m % 90, pc = b[a];
    if (a == s) return 0;
    int side = pc > 0 ? -1 : 1, gain[32], d = 0;
    gain[0] = VV[iabs(b[s])];
    int onsq = VV[iabs(pc)];
    b[s] = pc; b[a] = 0;
    while (d < 31) {
        int v, from = least_att(b, s, side, &v);
        if (from < 0) break;
        d++;
        gain[d] = onsq - gain[d - 1];
        if ((-gain[d - 1] > gain[d] ? -gain[d - 1] : gain[d]) < 0) break;
        b[s] = b[from]; b[from] = 0; onsq = v; side = -side;
    }
    while (d > 0) { gain[d - 1] = -(-gain[d - 1] > gain[d] ? -gain[d - 1] : gain[d]); d--; }
    return gain[0];
}
/* 2026-12-17 스톡피시식 see_ge: see(m) >= thr 인지만, 답이 정해지면 바로 멈춤. 옛 see 는 되잡힌 뒤 상대가
 * 또 잡는 경우를 빼먹어 너무 낙관적인 때가 있었음(0.09%). TV(27) 켜면 이쪽을 씀 */
static int see_ge_sf(const int8_t *board, int m, int thr) {
    int a = m / 90, s = m % 90, pc = board[a];
    if (a == s) return 0 >= thr;
    int swap = VV[iabs(board[s])] - thr;
    if (swap < 0) return 0;
    swap = VV[iabs(pc)] - swap;
    if (swap <= 0) return 1;
    int8_t b[90];
    memcpy(b, board, 90);
    b[s] = pc; b[a] = 0;
    int side = pc > 0 ? -1 : 1, res = 1;
    for (int d = 0; d < 32; d++) {
        int v, from = least_att(b, s, side, &v);
        if (from < 0) break;
        res ^= 1;
        if ((swap = v - swap) < res) break;
        b[s] = b[from]; b[from] = 0; side = -side;
    }
    return res;
}
#define SEE_GE(b, m, t) (TV(27, 0) ? see_ge_sf((b), (m), (t)) : (see((b), (m)) >= (t)))
#if F_CONT
static int16_t CONTH[15 * 90][15 * 90];   /* 같이 씀: [앞 수 (말, 도착)][이 수 (말, 도착)] */
#endif

#if P_KS
/* 내 궁 둘레(좌우 2줄·앞뒤 3칸)에 들어온 적 말 점수 + 궁과 같은 세로줄의 적 포 */
static int king_danger(const int8_t *board, int side, const int *ks) {
    int k = side == 1 ? ks[0] : ks[1];
    if (k < 0) return 99;
    int kf = k % 9, kr = k / 9, d = 0;
    static const int W[8] = {0, 0, 0, 1, 2, 3, 2, 1};   /* 궁 사 상 마 차 포 졸 */
    for (int r = kr - 3; r <= kr + 3; r++) {
        if (r < 0 || r > 9) continue;
        for (int f = kf - 2; f <= kf + 2; f++) {
            if (f < 0 || f > 8) continue;
            int p = board[r * 9 + f];
            if (p * side < 0) d += W[p < 0 ? -p : p];
        }
    }
    for (int r = 0; r < 10; r++) {
        int p = board[r * 9 + kf];
        if (p == -6 * side && (r < kr - 3 || r > kr + 3)) d += 2;
    }
    return d;
}
#endif

#if P_SCR
/* s 칸의 포 · 마 · 상이 노리는 가장 비싼 상대 말 값 (궁 · 졸 · 포는 뺌) */
static int piece_threat(const int8_t *b, int s) {
    int p = b[s], side = p > 0 ? 1 : -1, k = p > 0 ? p : -p, best = 0;
    if (k == 6) {
        for (int d = 0; d < NDIR[s]; d++) {
            int screen = 0;
            for (int i = 0; i < RAYN[s][d]; i++) {
                int q = b[RAYS[s][d][i]];
                if (!screen) { if (q) { if (q == 6 || q == -6) break; screen = 1; } continue; }
                if (q) { int aq = q > 0 ? q : -q; if (q * side < 0 && aq != 6 && aq != 1 && aq != 7 && VV[aq] > best) best = VV[aq]; break; }
            }
        }
    } else if (k == 4) {
        for (int i = 0; i < NMN[s]; i++)
            if (b[NM[s][i][0]] == 0) { int q = b[NM[s][i][1]], aq = q > 0 ? q : -q; if (q * side < 0 && aq != 1 && aq != 7 && VV[aq] > best) best = VV[aq]; }
    } else if (k == 3) {
        for (int i = 0; i < EMN[s]; i++)
            if (b[EM[s][i][0]] == 0 && b[EM[s][i][1]] == 0) { int q = b[EM[s][i][2]], aq = q > 0 ? q : -q; if (q * side < 0 && aq != 1 && aq != 7 && VV[aq] > best) best = VV[aq]; }
    }
    return best;
}
/* 조용한 수 m(a→t)이 받침 · 멱을 바꿔 (1) 내 포 · 마 · 상이 비싼 말(마 이상)을 새로 노리게 되거나
   (2) 상대 포 · 마 · 상의 노림을 막으면 1. 움직인 두 칸과 같은 줄의 포, 근처 마 · 상만 본다 */
static int quiet_tactic(int8_t *b, int m, int side) {
    int a = m / 90, t = m % 90;
    if (a == t || b[t] != 0) return 0;
    int cand[48], nc = 0;
    for (int e = 0; e < 2; e++) {
        int sq = e ? t : a, f = sq % 9, r = sq / 9;
        for (int x = 0; x < 9; x++) { int s2 = r * 9 + x; int k = b[s2] > 0 ? b[s2] : -b[s2]; if (k == 6 && s2 != a) cand[nc++] = s2; }
        for (int y = 0; y < 10; y++) { int s2 = y * 9 + f; int k = b[s2] > 0 ? b[s2] : -b[s2]; if (k == 6 && s2 != a && y != r) cand[nc++] = s2; }
        for (int dy = -3; dy <= 3; dy++) for (int dx = -3; dx <= 3; dx++) {   /* 마 · 상은 멱이 이 칸이면 3칸 안 */
            int x = f + dx, y = r + dy;
            if (x < 0 || x > 8 || y < 0 || y > 9 || (dx == 0 && dy == 0)) continue;
            int s2 = y * 9 + x, k = b[s2] > 0 ? b[s2] : -b[s2];
            if ((k == 4 && (dx * dx + dy * dy) == 1) || (k == 3 && (dx * dx + dy * dy) <= 5)) { if (s2 != a && nc < 46) cand[nc++] = s2; }
        }
    }
    int before[48];
    for (int i = 0; i < nc; i++) before[i] = piece_threat(b, cand[i]);
    int pc = b[a], k0 = pc > 0 ? pc : -pc, mb = (k0 >= 3 && k0 <= 6 && k0 != 5) ? piece_threat(b, a) : 0;
    b[t] = pc; b[a] = 0;
    int res = 0;
    if (k0 == 3 || k0 == 4 || k0 == 6) { int ma = piece_threat(b, t); if (ma > mb && ma >= 250) res = 1; }
    for (int i = 0; i < nc && !res; i++) {
        int c = cand[i], af = piece_threat(b, c), mine = (b[c] > 0) == (side > 0);
        if (mine ? (af > before[i] && af >= 250) : (af < before[i] && before[i] >= 250)) res = 1;
    }
    b[a] = pc; b[t] = 0;
    return res;
}
#endif

static int in_check(const int8_t *board, int side, const int *ks) {
    int k = side == 1 ? ks[0] : ks[1];
    if (k < 0) return 1;
    return attacked(board, k, -side);
}

#ifndef BIKJANG
#define BIKJANG 0   /* 2026-12-06: 빅장 규칙 없음(PC janggi_rules.BIKJANG 과 같게) */
#endif
static int bikjang(const int8_t *board, const int *ks) {
    if (!BIKJANG) return 0;
    int a = ks[0], b = ks[1];
    if (a < 0 || b < 0 || a % 9 != b % 9) return 0;
    int lo = a < b ? a : b, hi = a < b ? b : a;
    for (int s = lo + 9; s < hi; s += 9)
        if (board[s] != 0) return 0;
    return 1;
}

static int gen_pseudo(const int8_t *board, int side, int *out, int caps) {
    int n = 0;
    for (int s = 0; s < 90; s++) {
        int p = board[s];
        if (p * side <= 0) continue;
        int k = p > 0 ? p : -p;
        if (k <= 2) {
            for (int i = 0; i < KAN[s]; i++) {
                int t = KA[s][i], q = board[t];
                if (q * side <= 0 && (q != 0 || !caps)) out[n++] = s * 90 + t;
            }
        } else if (k == 5) {
            for (int d = 0; d < NDIR[s]; d++)
                for (int i = 0; i < RAYN[s][d]; i++) {
                    int t = RAYS[s][d][i], q = board[t];
                    if (q == 0) {
                        if (!caps) out[n++] = s * 90 + t;
                    } else {
                        if (q * side < 0) out[n++] = s * 90 + t;
                        break;
                    }
                }
        } else if (k == 6) {
            for (int d = 0; d < NDIR[s]; d++) {
                int screen = 0;
                for (int i = 0; i < RAYN[s][d]; i++) {
                    int t = RAYS[s][d][i], q = board[t];
                    if (!screen) {
                        if (q != 0) {
                            if (q == 6 || q == -6) break;
                            screen = 1;
                        }
                        continue;
                    }
                    if (q == 0) {
                        if (!caps) out[n++] = s * 90 + t;
                    } else {
                        if (q * side < 0 && q != 6 && q != -6) out[n++] = s * 90 + t;
                        break;
                    }
                }
            }
        } else if (k == 4) {
            for (int i = 0; i < NMN[s]; i++)
                if (board[NM[s][i][0]] == 0) {
                    int t = NM[s][i][1], q = board[t];
                    if (q * side <= 0 && (q != 0 || !caps)) out[n++] = s * 90 + t;
                }
        } else if (k == 3) {
            for (int i = 0; i < EMN[s]; i++)
                if (board[EM[s][i][0]] == 0 && board[EM[s][i][1]] == 0) {
                    int t = EM[s][i][2], q = board[t];
                    if (q * side <= 0 && (q != 0 || !caps)) out[n++] = s * 90 + t;
                }
        } else {
            int ci = side == 1 ? 0 : 1;
            for (int i = 0; i < PMN[ci][s]; i++) {
                int t = PM[ci][s][i], q = board[t];
                if (q * side <= 0 && (q != 0 || !caps)) out[n++] = s * 90 + t;
            }
        }
    }
    return n;
}

/* 합법 수(시험용). 쉼 포함 */
int jg_gen_legal(int8_t *board, int side, int *ks, int *out) {
    int tmp[MAXMV];
    int bik = bikjang(board, ks);
    int n = gen_pseudo(board, side, tmp, 0), c = 0, ki = side == 1 ? 0 : 1;
    for (int i = 0; i < n; i++) {
        int m = tmp[i], a = m / 90, b = m % 90;
        int cap = board[b], pc = board[a];
        board[b] = pc; board[a] = 0;
        if (pc == side) ks[ki] = b;
        int ok = !in_check(board, side, ks);
        if (ok && bik && cap != -side) ok = !bikjang(board, ks);
        board[a] = pc; board[b] = cap;
        if (pc == side) ks[ki] = a;
        if (ok) out[c++] = m;
    }
    if (bik || !in_check(board, side, ks)) out[c++] = ks[ki] * 90 + ks[ki];
    return c;
}

static int gen_moves(const int8_t *board, int side, const int *ks, int *out, int caps, int chk, int bik) {
    int n = gen_pseudo(board, side, out, caps);
    if (bik || (!chk && !caps)) {
        int k = side == 1 ? ks[0] : ks[1];
        out[n++] = k * 90 + k;
    }
    return n;
}

static inline uint64_t tt_pack(int m, int depth, int flag, int score) {
    uint64_t mm = m >= 0 ? (uint64_t)m : 8191;
    return mm | ((uint64_t)(depth < 127 ? depth : 127) << 13) | ((uint64_t)flag << 20) | ((uint64_t)(score + 65536) << 22);
}

static inline int tick(void) {
    CNT[0]++;
    if ((CNT[0] & 1023) == 0 && (CNT[0] >= CNT[2] || (DEADLINE > 0 && now_s() >= DEADLINE)
                                 || (T->helper && __atomic_load_n(&DONE_GEN, __ATOMIC_RELAXED) >= T->gen))) CNT[1] = 1;
    return (int)CNT[1];
}

static inline int pv(int p, int s) { return PV[p + 7][s]; }
#ifndef F_CORR
#define F_CORR 1
#endif
#if F_CORR
/* 평가 보정 기록(2026-12-14): 같은 졸 모양에서 신경망 평가가 실제 탐색 결과와 얼마나 어긋났는지 쌓아 두고
   정적 평가에 더함. 켜기 = TV(18,1). 값은 1/256 점 단위, 여러 일꾼이 같이 씀(조금 엉켜도 괜찮음) */
static int CORRH[2][1 << 14];
static inline uint64_t pawn_key(const int8_t *b) {
    uint64_t k = 0;
    for (int s = 0; s < 90; s++) { int p = b[s]; if (p == 7 || p == -7) k ^= Z[p + 7][s]; }
    return k;
}
#endif

/* ───────── 궁성 NNUE (PC fastjang_y 와 같은 식, float) ───────── */
#ifndef NN_L1
#define NN_L1 128
#endif
#define NN_FTN 10531
#define P_FB (NN_FTN * NN_L1)
#ifndef NN_HEADS
#define NN_HEADS 1
#endif
#ifndef NN_MODE          /* 0 머리 하나 · 1 기물 수로 머리 고르기(버킷) · 2 관리자가 머리 비중 정하기(전문가 혼합) */
#define NN_MODE 0
#endif
#define NN_HS (32 * 2 * NN_L1 + 32 + 32 * 32 + 32 + 32 + 1)
#define P_W1e(e) (P_FB + NN_L1 + (e) * NN_HS)
#define P_B1e(e) (P_W1e(e) + 32 * 2 * NN_L1)
#define P_W2e(e) (P_B1e(e) + 32)
#define P_B2e(e) (P_W2e(e) + 32 * 32)
#define P_WOe(e) (P_B2e(e) + 32)
#define P_BOe(e) (P_WOe(e) + 32)
#define P_W1 P_W1e(0)
#define P_B1 P_B1e(0)
#define P_W2 P_W2e(0)
#define P_B2 P_B2e(0)
#define P_WO P_WOe(0)
#define P_BO P_BOe(0)
#define P_GW (P_FB + NN_L1 + NN_HEADS * NN_HS)
#define P_GB (P_GW + (NN_MODE == 2 ? NN_HEADS * 2 * NN_L1 : 0))
#define NN_TOTAL (P_GB + (NN_MODE == 2 ? NN_HEADS : 0))
float NNW[NN_TOTAL];                 /* nn.bin 을 JS 가 여기에 씀 (float32, 1357409개) */
/* 정수판(2026-12-07): 누산기 int16(×QA), 첫 층 가중치 int16(×QB). NNW(float)에서 처음 한 번 만듦 */
#define QA 1024
#define QB 512
static int16_t FTQ[NN_FTN * NN_L1], FBQ[NN_L1];
static int16_t W1Q[NN_HEADS * 32 * 2 * NN_L1] __attribute__((aligned(32)));
static float W2T[NN_HEADS * 32 * 32] __attribute__((aligned(32)));   /* 둘째 층 가중치 전치(열 순서) — AVX2 용 */
static int QREADY = 0;
static inline int16_t q16(float x, float sc) {
    float y = x * sc; int v = (int)(y >= 0 ? y + 0.5f : y - 0.5f);
    return (int16_t)(v > 32767 ? 32767 : (v < -32767 ? -32767 : v));
}
static void nn_quant(void) {
    for (int i = 0; i < NN_FTN * NN_L1; i++) FTQ[i] = q16(NNW[i], QA);
    for (int j = 0; j < NN_L1; j++) FBQ[j] = q16(NNW[P_FB + j], QA);
    for (int e = 0; e < NN_HEADS; e++) {
        for (int i = 0; i < 32 * 2 * NN_L1; i++) W1Q[e * 64 * NN_L1 + i] = q16(NNW[P_W1e(e) + i], QB);
        for (int i = 0; i < 32; i++) for (int j = 0; j < 32; j++) W2T[e * 1024 + j * 32 + i] = NNW[P_W2e(e) + i * 32 + j];
    }
    QREADY = 1;
}
/* 판 기록(연속 반복 판정용): 게임에서 이미 나온 국면의 열쇠 */
#define GH_MAX 512
static uint64_t GHK[GH_MAX];
static int GHN = 0;

static inline int flipq(int s) { return (9 - s / 9) * 9 + s % 9; }

static inline int nn_feat(int v, int p, int s, int kb) {
    int c = v == 0 ? 1 : -1;
    int a = p > 0 ? p : -p;
    int kind;
    if (p * c > 0) {
        if (a == 1) return -1;
        kind = a - 2;
    } else {
        kind = 6 + a - 1;
    }
    int sq = v == 0 ? s : flipq(s);
    return kb * (13 * 90) + kind * 90 + sq;
}

static inline int nn_kb(int v, const int *ks) {
    int k = ks[v];
    int sv = v == 0 ? k : flipq(k);
    return (sv / 9) * 3 + (sv % 9 - 3);
}

static void nn_refresh(int ply, int v, const int8_t *board, const int *ks) {
    if (!QREADY) nn_quant();
    int kb = nn_kb(v, ks);
    int16_t *acc = ACC[ply][v];
    for (int j = 0; j < NN_L1; j++) acc[j] = FBQ[j];
    for (int s = 0; s < 90; s++) {
        int p = board[s];
        if (p == 0) continue;
        int f = nn_feat(v, p, s, kb);
        if (f < 0) continue;
        const int16_t *row = FTQ + f * NN_L1;
        for (int j = 0; j < NN_L1; j++) acc[j] = (int16_t)(acc[j] + row[j]);
    }
}

static inline void acc_copy(int ply) {
    memcpy(ACC[ply + 1], ACC[ply], sizeof(ACC[0]));
}

/* 수를 둔 뒤(판·궁 자리 이미 바뀜) ACC[ply+1] 만들기 */
static void acc_move(int ply, const int8_t *board, const int *ks, int pc, int a, int b, int cap) {
    for (int v = 0; v < 2; v++) {
        int own_king = v == 0 ? 1 : -1;
        if (pc == own_king) {
            nn_refresh(ply + 1, v, board, ks);
            continue;
        }
        int kb = nn_kb(v, ks);
        int f1 = nn_feat(v, pc, a, kb), f2 = nn_feat(v, pc, b, kb);
        int f3 = cap != 0 ? nn_feat(v, cap, b, kb) : -1;
        const int16_t *r1 = FTQ + f1 * NN_L1, *r2 = FTQ + f2 * NN_L1;
        int16_t *src = ACC[ply][v], *dst = ACC[ply + 1][v];
        if (f3 >= 0) {
            const int16_t *r3 = FTQ + f3 * NN_L1;
            for (int j = 0; j < NN_L1; j++) dst[j] = (int16_t)(src[j] - r1[j] + r2[j] - r3[j]);
        } else {
            for (int j = 0; j < NN_L1; j++) dst[j] = (int16_t)(src[j] - r1[j] + r2[j]);
        }
    }
}

static inline float nn_clip(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

/* 둘 차례 기준 점수 (cp) */
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#if !defined(__wasm_simd128__) && defined(__AVX2__)
#include <immintrin.h>
#endif
/* 머리 하나: 첫 층 출력 h(정수, ×QA) → 점수(1 = 300점). 2026-12-20 머리 여러 개 지원 */
static float nn_head(const int16_t *h, int e) {
    float h2[32] __attribute__((aligned(32)));
#ifdef __wasm_simd128__
    const v128_t sc = wasm_f32x4_splat(1.0f / ((float)QA * QB)), fz = wasm_f32x4_splat(0.0f), f1 = wasm_f32x4_splat(1.0f);
    for (int g = 0; g < 32; g += 4) {
        v128_t s4[4];
        for (int k = 0; k < 4; k++) {
            const int16_t *w = W1Q + e * 64 * NN_L1 + (g + k) * 2 * NN_L1;
            v128_t s0 = wasm_i32x4_splat(0), s1 = wasm_i32x4_splat(0);
            for (int j = 0; j < 2 * NN_L1; j += 16) {
                s0 = wasm_i32x4_add(s0, wasm_i32x4_dot_i16x8(wasm_v128_load(&h[j]), wasm_v128_load(&w[j])));
                s1 = wasm_i32x4_add(s1, wasm_i32x4_dot_i16x8(wasm_v128_load(&h[j + 8]), wasm_v128_load(&w[j + 8])));
            }
            s4[k] = wasm_i32x4_add(s0, s1);
        }
        v128_t t0 = wasm_i32x4_add(wasm_i32x4_shuffle(s4[0], s4[1], 0, 4, 1, 5), wasm_i32x4_shuffle(s4[0], s4[1], 2, 6, 3, 7));
        v128_t t1 = wasm_i32x4_add(wasm_i32x4_shuffle(s4[2], s4[3], 0, 4, 1, 5), wasm_i32x4_shuffle(s4[2], s4[3], 2, 6, 3, 7));
        v128_t r = wasm_i32x4_add(wasm_i32x4_shuffle(t0, t1, 0, 1, 4, 5), wasm_i32x4_shuffle(t0, t1, 2, 3, 6, 7));
        v128_t v = wasm_f32x4_add(wasm_v128_load(&NNW[P_B1e(e) + g]), wasm_f32x4_mul(wasm_f32x4_convert_i32x4(r), sc));
        wasm_v128_store(&h2[g], wasm_f32x4_min(wasm_f32x4_max(v, fz), f1));
    }
    v128_t o[8];
    for (int k = 0; k < 8; k++) o[k] = wasm_v128_load(&NNW[P_B2e(e) + 4 * k]);
    for (int j = 0; j < 32; j++) {
        const float *w = W2T + e * 1024 + j * 32; v128_t x = wasm_f32x4_splat(h2[j]);
        for (int k = 0; k < 8; k++) o[k] = wasm_f32x4_add(o[k], wasm_f32x4_mul(wasm_v128_load(w + 4 * k), x));
    }
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int k = 0; k < 8; k++) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_min(wasm_f32x4_max(o[k], fz), f1), wasm_v128_load(&NNW[P_WOe(e) + 4 * k])));
    float sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1) + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    return NNW[P_BOe(e)] + sum;
#elif defined(__AVX2__)
    const __m256 sc = _mm256_set1_ps(1.0f / ((float)QA * QB)), fz = _mm256_setzero_ps(), f1 = _mm256_set1_ps(1.0f);
    for (int g = 0; g < 32; g += 8) {
        __m256i s8[8];
        for (int k = 0; k < 8; k++) {
            const int16_t *w = W1Q + e * 64 * NN_L1 + (g + k) * 2 * NN_L1;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            for (int j = 0; j < 2 * NN_L1; j += 32) {
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)&h[j]), _mm256_load_si256((const __m256i *)&w[j])));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)&h[j + 16]), _mm256_load_si256((const __m256i *)&w[j + 16])));
            }
            s8[k] = _mm256_add_epi32(a0, a1);
        }
        __m256i t0 = _mm256_hadd_epi32(s8[0], s8[1]), t1 = _mm256_hadd_epi32(s8[2], s8[3]);
        __m256i t2 = _mm256_hadd_epi32(s8[4], s8[5]), t3 = _mm256_hadd_epi32(s8[6], s8[7]);
        __m256i u0 = _mm256_hadd_epi32(t0, t1), u1 = _mm256_hadd_epi32(t2, t3);
        __m256i r = _mm256_add_epi32(_mm256_permute2x128_si256(u0, u1, 0x20), _mm256_permute2x128_si256(u0, u1, 0x31));
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(&NNW[P_B1e(e) + g]), _mm256_mul_ps(_mm256_cvtepi32_ps(r), sc));
        _mm256_storeu_ps(&h2[g], _mm256_min_ps(_mm256_max_ps(v, fz), f1));
    }
    __m256 o0 = _mm256_loadu_ps(&NNW[P_B2e(e)]), o1 = _mm256_loadu_ps(&NNW[P_B2e(e) + 8]);
    __m256 o2 = _mm256_loadu_ps(&NNW[P_B2e(e) + 16]), o3 = _mm256_loadu_ps(&NNW[P_B2e(e) + 24]);
    for (int j = 0; j < 32; j++) {
        const float *w = W2T + e * 1024 + j * 32; __m256 x = _mm256_set1_ps(h2[j]);
        o0 = _mm256_fmadd_ps(_mm256_load_ps(w), x, o0); o1 = _mm256_fmadd_ps(_mm256_load_ps(w + 8), x, o1);
        o2 = _mm256_fmadd_ps(_mm256_load_ps(w + 16), x, o2); o3 = _mm256_fmadd_ps(_mm256_load_ps(w + 24), x, o3);
    }
    __m256 acc = _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(o0, fz), f1), _mm256_loadu_ps(&NNW[P_WOe(e)]));
    acc = _mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(o1, fz), f1), _mm256_loadu_ps(&NNW[P_WOe(e) + 8]), acc);
    acc = _mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(o2, fz), f1), _mm256_loadu_ps(&NNW[P_WOe(e) + 16]), acc);
    acc = _mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(o3, fz), f1), _mm256_loadu_ps(&NNW[P_WOe(e) + 24]), acc);
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q)); q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
    return NNW[P_BOe(e)] + _mm_cvtss_f32(q);
#else
    for (int i = 0; i < 32; i++) {
        const int16_t *w = W1Q + e * 64 * NN_L1 + i * 2 * NN_L1;
        int32_t t = 0;
        for (int j = 0; j < 2 * NN_L1; j++) t += (int32_t)h[j] * w[j];
        h2[i] = nn_clip(NNW[P_B1e(e) + i] + (float)t * (1.0f / ((float)QA * QB)));
    }
    float out = NNW[P_BOe(e)];
    for (int i = 0; i < 32; i++) {
        float t = NNW[P_B2e(e) + i];
        const float *w = NNW + P_W2e(e) + i * 32;
        for (int j = 0; j < 32; j++) t += w[j] * h2[j];
        out += NNW[P_WOe(e) + i] * nn_clip(t);
    }
    return out;
#endif
}
static int nn_eval(int ply, int side, const int8_t *board) {
    int us = side == 1 ? 0 : 1;
    int16_t h[2 * NN_L1] __attribute__((aligned(32)));
#ifdef __wasm_simd128__
    /* 2026-12-17 속도: 첫 층 4개 신경씩 합 모으기, 둘째 층 전치 가중치로 한꺼번에 */
    const v128_t lo = wasm_i16x8_splat(0), hi = wasm_i16x8_splat(QA);
    for (int j = 0; j < NN_L1; j += 8) {
        v128_t a = wasm_v128_load(&ACC[ply][us][j]), b = wasm_v128_load(&ACC[ply][1 - us][j]);
        wasm_v128_store(&h[j], wasm_i16x8_max(wasm_i16x8_min(a, hi), lo));
        wasm_v128_store(&h[NN_L1 + j], wasm_i16x8_max(wasm_i16x8_min(b, hi), lo));
    }
#elif defined(__AVX2__)
    /* 2026-12-17 속도: 첫 층은 8개 신경씩 묶어 합을 한 번에 모으고, 둘째 층은 전치 가중치로 FMA */
    const __m256i lo = _mm256_setzero_si256(), hi = _mm256_set1_epi16(QA);
    for (int j = 0; j < NN_L1; j += 16) {
        __m256i a = _mm256_loadu_si256((const __m256i *)&ACC[ply][us][j]), b = _mm256_loadu_si256((const __m256i *)&ACC[ply][1 - us][j]);
        _mm256_storeu_si256((__m256i *)&h[j], _mm256_max_epi16(_mm256_min_epi16(a, hi), lo));
        _mm256_storeu_si256((__m256i *)&h[NN_L1 + j], _mm256_max_epi16(_mm256_min_epi16(b, hi), lo));
    }
#else
    for (int j = 0; j < NN_L1; j++) {
        int a = ACC[ply][us][j], b = ACC[ply][1 - us][j];
        h[j] = (int16_t)(a < 0 ? 0 : (a > QA ? QA : a));
        h[NN_L1 + j] = (int16_t)(b < 0 ? 0 : (b > QA ? QA : b));
    }
#endif
#if NN_MODE == 1
    int c = -3; for (int s = 0; s < 90; s++) c += board[s] != 0;   /* 궁 빼고 기물 수 - 1 */
    int bk = c < 0 ? 0 : c / 4; if (bk > NN_HEADS - 1) bk = NN_HEADS - 1;
    return (int)(nn_head(h, bk) * 300.0f);
#elif NN_MODE == 2
    float g[NN_HEADS], mx = -1e30f, z = 0.0f, out = 0.0f;
    for (int e = 0; e < NN_HEADS; e++) { const float *w = NNW + P_GW + e * 2 * NN_L1; float t = 0.0f;
        for (int j = 0; j < 2 * NN_L1; j++) t += w[j] * (float)h[j];
        g[e] = NNW[P_GB + e] + t * (1.0f / QA); if (g[e] > mx) mx = g[e]; }
    for (int e = 0; e < NN_HEADS; e++) { g[e] = __builtin_expf(g[e] - mx); z += g[e]; }
    for (int e = 0; e < NN_HEADS; e++) if (g[e] > 0.002f * z) out += g[e] * nn_head(h, e);   /* 비중이 아주 작은 머리는 건너뜀 */
    return (int)(out / z * 300.0f);
#else
    (void)board;
    return (int)(nn_head(h, 0) * 300.0f);
#endif
}

/* 평가 기억표: 같은 국면(둘 차례 포함 열쇠)의 신경망 점수를 다시 계산하지 않음 */
static inline int nn_eval_c(int ply, int side, uint64_t key, const int8_t *board) {
    uint32_t i = (uint32_t)(key >> 7) & ((1u << EC_BITS) - 1);
    if (ECK[i] == key) return ECV[i];
    int v = nn_eval(ply, side, board);
    ECK[i] = key; ECV[i] = v;
    return v;
}

static void hist_key_add(const int8_t *board, int side) {
    if (GHN >= GH_MAX) return;
    uint64_t k = 0;
    for (int s = 0; s < 90; s++) if (board[s]) k ^= Z[board[s] + 7][s];
    GHK[GHN++] = side == -1 ? k ^ ZS : k;
}

static int qsearch(int8_t *board, int *ks, int side, uint64_t key, int ev, int alpha, int beta, int ply) {
    if (tick()) return 0;
    if (ply >= MAXPLY - 1) return nn_eval(ply, side, board);
#if F_QTT
    /* 정지 탐색도 치환표를 봄(깊이 0 칸) */
    uint64_t qidx = key & TT_MASK, qdata = TD[qidx];
    int qttm = -1, old_alpha = alpha;
    if ((TK[qidx] ^ qdata) == key) {
        qttm = (int)(qdata & 8191);
        if (qttm == 8191) qttm = -1;
        int f = (int)((qdata >> 20) & 3);
        int sc = (int)(int64_t)(qdata >> 22) - 65536;
        if (sc > MATE - 300) sc -= ply;
        else if (sc < -MATE + 300) sc += ply;
        if (f == 0 || (f == 1 && sc >= beta) || (f == 2 && sc <= alpha)) return sc;
    }
#endif
    int chk = in_check(board, side, ks);
    int best = -INF;
    if (!chk) {
        best = nn_eval_c(ply, side, key, board);
        if (best >= beta) return best;
        if (best > alpha) alpha = best;
    }
    int bik = chk ? bikjang(board, ks) : 0;
    int *mv = MV[ply];
    int32_t *ms = MS[ply];
    int n = gen_moves(board, side, ks, mv, !chk, chk, bik);
    for (int i = 0; i < n; i++) {
        int m = mv[i], v = board[m % 90];
        ms[i] = v != 0 ? (VAL[iabs(v)] * 100 - VAL[iabs(board[m / 90])]) : 0;
#if F_QTT
        if (m == qttm) ms[i] = 10000000;
#endif
    }
#if F_QTT
    int bestm = -1;
#endif
    int ki = side == 1 ? 0 : 1, legal = 0;
    for (int i = 0; i < n; i++) {
        int bi = i;
        for (int j = i + 1; j < n; j++)
            if (ms[j] > ms[bi]) bi = j;
        int m = mv[bi]; mv[bi] = mv[i]; mv[i] = m;
        int32_t x = ms[bi]; ms[bi] = ms[i]; ms[i] = x;
        int a = m / 90, b = m % 90;
        int cap = board[b], pc = board[a], nev = ev;
        uint64_t nk = key ^ ZS;
        if (!chk && cap != 0 && cap != -side && best + VAL[iabs(cap)] + 200 < alpha) continue;
#if F_SEE
        if (!chk && cap != -side && VV[iabs(pc)] > VV[iabs(cap)] && !SEE_GE(board, m, 0)) continue;
#endif
        if (a != b) {
            board[b] = pc; board[a] = 0;
            if (pc == side) ks[ki] = b;
            int bad = in_check(board, side, ks) || (bik && cap != -side && bikjang(board, ks));
            if (bad || cap == -side) {
                board[a] = pc; board[b] = cap;
                if (pc == side) ks[ki] = a;
                if (bad) continue;
                return MATE - ply - 1;
            }
            if (!F_SEE && !chk && VAL[iabs(pc)] > VAL[iabs(cap)] + 50 && attacked(board, b, -side)) {
                board[a] = pc; board[b] = cap;
                if (pc == side) ks[ki] = a;
                continue;
            }
            nev = ev - pv(pc, a) + pv(pc, b) - pv(cap, b);
            nk ^= Z[pc + 7][a] ^ Z[pc + 7][b];
            if (cap != 0) nk ^= Z[cap + 7][b];
            acc_move(ply, board, ks, pc, a, b, cap);
        } else {
            acc_copy(ply);
        }
        legal++;
        int sc = -qsearch(board, ks, -side, nk, nev, -beta, -alpha, ply + 1);
        if (a != b) {
            board[a] = pc; board[b] = cap;
            if (pc == side) ks[ki] = a;
        }
        if (CNT[1]) return 0;
        if (sc > best) {
            best = sc;
#if F_QTT
            bestm = m;
#endif
            if (sc > alpha) {
                alpha = sc;
                if (alpha >= beta) break;
            }
        }
    }
    if (chk && legal == 0) return -MATE + ply;
#if F_QTT
    /* 다른 국면의 깊은 칸은 덮어쓰지 않음 */
    uint64_t od = TD[qidx];
    if (best > -INF && ((TK[qidx] ^ od) == key || ((od >> 13) & 127) == 0)) {
        int st = best;
        if (st > MATE - 300) st += ply;
        else if (st < -MATE + 300) st -= ply;
        uint64_t d = tt_pack(bestm, 0, best <= old_alpha ? 2 : (best >= beta ? 1 : 0), st);
        TD[qidx] = d;
        TK[qidx] = key ^ d;
    }
#endif
    return best;
}

static const int LMR[64][64] = {
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
{0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2},
{0,0,0,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3},
{0,0,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3},
{0,0,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4},
{0,0,1,1,1,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4},
{0,0,1,1,1,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4},
{0,0,1,1,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5},
{0,0,1,1,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
{0,0,1,1,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
{0,0,1,1,2,2,2,2,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
{0,0,1,1,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
{0,0,1,1,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
{0,0,1,1,2,2,2,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6},
{0,0,1,2,2,2,2,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,2,3,3,3,3,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
{0,0,1,2,2,3,3,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7},
{0,0,1,2,2,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,3,3,3,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
{0,0,1,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8},
{0,0,1,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,4,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
{0,0,1,2,3,3,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9},
{0,0,1,2,3,3,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,9},
{0,0,1,2,3,3,4,4,4,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,9,9}};

#ifdef DBG_HIS
int DBGH[2][10];
int dbg(int i) { return DBGH[i / 10][i % 10]; }
#endif
/* ── 배운 표(2026-12-22): 줄이는 깊이를 무작위로 바꿔 가며 모은 실험 자료에서 뽑은 규칙 ──
   늦은 조용한 수마다 '알파를 넘길 가망'을 셈해 (A) 두기 전에 버리고 (B) 둔 뒤 평가로 다시 보고 버리거나 줄임.
   쉼 기준: 장기는 한수쉼이 합법이라, 둔 뒤 평가가 '그냥 쉬었을 때 평가'보다 나쁜 수는 볼 까닭이 거의 없음.
   무게(LP_W)는 자료에서, '얼마나 조심할까'(놓침 하나를 몇 마디로 칠까)만 손잡이로 뺌:
   TV28 켜기(1) · TV29 그만 읽기 단계(0 끔, 1~3) · TV30 둔 뒤 평가를 쓰기 시작하는 깊이 · TV31~36 조심 단계x100 (깊이 1 / 2 / 3-4 / 5-6 / 7-8 / 9+,
   0~500, 음수면 그 깊이는 예전 규칙) · TV37 줄이는 양 % */
struct LPX { float ta, tb; int useb; int8_t r[18]; };
static struct LPX LPX_[10];
static int LPX_ON = 0;
static void lpx_setup(void) {
    static const int ZN[10] = {0, 1, 2, 2, 3, 3, 4, 4, 5, 5};
    int on = TV(28, 0);
    if (on) for (int g = 0; g < 10; g++) {
        int lv = TV(31 + ZN[g], 100), ub = g + 1 >= TV(30, 3), rs = TV(37, 100);
        if (lv < 0) { LPX_[g].useb = -1; continue; }
        if (lv > (LPLEV - 1) * 100) lv = (LPLEV - 1) * 100;
        int k = lv / 100; if (k > LPLEV - 2) k = LPLEV - 2;
        float f = (float)(lv - k * 100) * 0.01f;
        const struct LPT *p = &LP_L[ub][g][k], *q = p + 1;
        LPX_[g].ta = p->ta + (q->ta - p->ta) * f; LPX_[g].tb = p->tb + (q->tb - p->tb) * f; LPX_[g].useb = ub;
        for (int i = 0; i < 18; i++) LPX_[g].r[i] = (int8_t)((p->r[i] + (q->r[i] - p->r[i]) * f) * (float)rs * 0.01f + 0.5f);
    }
    LPX_ON = on;
}
static inline float flog2(uint32_t v) { int k = 31 - __builtin_clz(v); return (float)k + (float)(v - (1u << k)) / (float)(1u << k); }
static inline float fclip(int v, int lo, int hi) { return (float)(v < lo ? lo : (v > hi ? hi : v)) * 0.01f; }

static int negamax(int8_t *board, int *ks, int side, uint64_t key, int ev, int depth, int alpha, int beta,
                   int ply, int can_null) {
    if (tick()) return 0;
    PATH[ply] = key;
    int rep = 0;
    for (int i = ply - 2; i >= 0; i -= 2)
        if (PATH[i] == key) { rep = 1; break; }
    if (!rep && ply > 0)
        for (int j = 0; j < GHN; j++)
            if (GHK[j] == key) { rep = 1; break; }
    int chk = in_check(board, side, ks);
    CK[ply] = chk;
    if (rep) {  /* 반복 = 비김. 단 연속 장군으로 만든 반복이면 장군 친 쪽 반칙패 */
        if (chk) return 10000;
        if (ply > 0 && CK[ply - 1]) return -10000;
        return 0;
    }
    if (chk && ply < MAXPLY - 10 && !TV(23, 0)) depth++;
    int cutn = CUTN[ply];
    if (depth <= 0 || ply >= MAXPLY - 4) return qsearch(board, ks, side, key, ev, alpha, beta, ply);
    uint64_t idx = key & TT_MASK;
    uint64_t data = TD[idx];
    int ttm = -1, tdep = -1, tf = -1, tsc = 0, excl = EXCL[ply];
    if ((TK[idx] ^ data) == key) {
        ttm = (int)(data & 8191);
        if (ttm == 8191) ttm = -1;
        tdep = (int)((data >> 13) & 127);
        tf = (int)((data >> 20) & 3);
        tsc = (int)(int64_t)(data >> 22) - 65536;
        if (tsc > MATE - 300) tsc -= ply;
        else if (tsc < -MATE + 300) tsc += ply;
        if (ply > 0 && !excl && tdep >= depth) {
            if (tf == 0 || (tf == 1 && tsc >= beta) || (tf == 2 && tsc <= alpha)) return tsc;
        }
    }
    (void)tf; (void)tsc;
#if F_IIR
    /* 기억표 수가 없는 깊은 마디는 한 수 덜 읽음(다음 번엔 기억표 수가 생김) */
    if (ttm < 0 && depth >= 4 && !excl) depth--;
#endif
    int ispv = beta - alpha > 1;
    int sev = 0, improving = 0, weak = 0, kmild = 0;   /* weak: 국면별로 가지치기를 약하게 할 마디 */
    SEV[ply] = NOSEV;
#if P_KS
    if (!chk && ply > 0 && depth <= 8 && king_danger(board, side, ks) >= KS_T) { if (KS_MILD) kmild = 1; else weak = 1; }
#endif
    int rawev = NOSEV, cidx = -1;
    if (!chk && ply > 0) {
        sev = nn_eval_c(ply, side, key, board);
        rawev = sev;
#if F_CORR
        if (TV(18, 0)) { cidx = (int)(pawn_key(board) & 16383); sev += CORRH[side == 1 ? 0 : 1][cidx] / 256; }
#endif
        SEV[ply] = sev;
        improving = ply >= 2 && SEV[ply - 2] != NOSEV && sev > SEV[ply - 2];
#if F_IMP
        int rfm = (improving ? 65 : 90) * depth;
#elif P_RFP
        int rfm = (improving ? TV(0, 70) : TV(1, 90)) * depth;
#else
        int rfm = 90 * depth;
#endif
        int rfl = TV(29, 0);
        if (rfl && depth <= 3 && !ispv && !weak && beta < MATE - 300 && beta > -MATE + 300) {   /* 쉬어도 이기나: 상대 차례로 본 점수(온도)까지 보고 그만 읽음 */
            int xb = sev - beta;
            if (xb >= 0) {
                const float *w = LR_W[rfl - 1][depth - 1];   /* 0~7 재료, 8 문턱, 9·10 상대 차례 점수가 가장 좋을·나쁠 때의 몫 */
                float z = w[0] + w[1] * fclip(xb, 0, 100) + w[2] * fclip(xb, 100, 400) + (improving ? w[3] : 0.0f) + (cutn ? w[4] : 0.0f);
                if (z + w[9] < w[8]) {                       /* 가장 좋아도 안 되면 그냥 더 읽음 */
                    if (z + w[10] >= w[8]) {                 /* 애매할 때만 상대 차례 점수를 셈 (쉼 읽기가 어차피 다시 씀) */
                        int pv_ = -nn_eval_c(ply, -side, key ^ ZS, board) - beta;
                        z += w[5] * fclip(pv_, -300, 0) + w[6] * fclip(pv_, 0, 100) + w[7] * fclip(pv_, 100, 300);
                    } else z += w[10];
                    if (z < w[8]) return sev;
                }
            }
        } else
        /* 되돌림 가지치기: 얕은 곳에서 이미 크게 앞서 있으면 더 안 읽음 */
        if (!ispv && !weak && depth <= (P_RFP ? TV(2, 8) : 6) && beta < MATE - 300 && beta > -MATE + 300 && sev - rfm >= beta)
            return sev;
#if P_RAZ
        /* 레이저링: 얕은데 크게 밀리면 잡기만 확인해 보고 그래도 못 미치면 끝 */
        if (!ispv && !excl && !weak && depth <= 3 && alpha > -MATE + 300 && sev + TV(3, 300) + TV(4, 150) * depth * depth < alpha) {
            int v = qsearch(board, ks, side, key, ev, alpha - 1, alpha, ply);
            if (CNT[1]) return 0;
            if (v < alpha) return v;
        }
#endif
    }
    (void)improving;
    if (can_null && !excl && ply > 0 && !chk && depth >= 3 && beta < MATE - 300 && sev >= beta) {
#if P_NMP
        int r = 3 + depth / 3 + ((sev - beta) / 200 < 3 ? (sev - beta) / 200 : 3);
#elif P_NMPA
        int r = 2 + depth / 4 + ((sev - beta) / 250 < 2 ? (sev - beta) / 250 : 2);
#elif P_NMPB
        int r = 3 + depth / 4;
#else
        int r = TV(5, 2) + depth / TV(6, 4);
#endif
        if ((weak || kmild) && r > 2) r--;
        acc_copy(ply);
        PREVP[ply] = 0; PREVM[ply] = -1;
        CUTN[ply + 1] = !cutn;
        int sc = -negamax(board, ks, -side, key ^ ZS, ev, depth - 1 - r, -beta, -beta + 1, ply + 1, 0);
        if (CNT[1]) return 0;
        if (sc >= beta) return beta;
#if P_MT
        if (sc < -MATE + 300) weak = 1;    /* 쉬면 외통 = 위협이 있음 */
#endif
    }
#if P_PC
    /* 프로브컷: 잡는 수가 얕게 읽어도 beta 보다 한참 위면 이 마디는 끊음 */
    if (!ispv && !excl && !weak && ply > 0 && !chk && depth >= 5 && beta > -MATE + 300 && beta < MATE - 600
        && !(ttm >= 0 && tdep >= depth - 3 && tsc < beta + TV(7, 200))) {
        int pb = beta + TV(7, 200), pbik = bikjang(board, ks), pki = side == 1 ? 0 : 1;
        int *pmv = MV[ply];
        int pn = gen_moves(board, side, ks, pmv, 1, 0, 0);
        for (int i = 0; i < pn; i++) {
            int m = pmv[i], a = m / 90, b = m % 90, pc = board[a], cap = board[b];
            if (a == b || cap == 0 || cap == -side) continue;
            if (!SEE_GE(board, m, pb - sev)) continue;
            board[b] = pc; board[a] = 0;
            if (pc == side) ks[pki] = b;
            int bad = in_check(board, side, ks) || (pbik && bikjang(board, ks));
            if (bad) { board[a] = pc; board[b] = cap; if (pc == side) ks[pki] = a; continue; }
            uint64_t nk = key ^ ZS ^ Z[pc + 7][a] ^ Z[pc + 7][b] ^ Z[cap + 7][b];
            int nev = ev - pv(pc, a) + pv(pc, b) - pv(cap, b);
            acc_move(ply, board, ks, pc, a, b, cap);
            PREVP[ply] = pc; PREVM[ply] = m;
            int v = -qsearch(board, ks, -side, nk, nev, -pb, -pb + 1, ply + 1);
            CUTN[ply + 1] = !cutn;
            if (v >= pb && !CNT[1]) v = -negamax(board, ks, -side, nk, nev, depth - 4, -pb, -pb + 1, ply + 1, 1);
            board[a] = pc; board[b] = cap;
            if (pc == side) ks[pki] = a;
            if (CNT[1]) return 0;
            if (v >= pb) return v;
        }
    }
#endif
#if F_SING
    /* 싱귤러 확장: 기억표 수를 빼고 얕게 읽어도 그 점수에 한참 못 미치면, 그 수 하나뿐 → 한 수 더 읽음 */
    int sext = 0;
    if (ply > 0 && !excl && ttm >= 0 && depth >= 6 && tdep >= depth - 3 && (tf == 0 || tf == 1)
        && tsc < MATE - 300 && tsc > -MATE + 300 && ply < MAXPLY - 12) {
        int sb = tsc - TV(8, 2) * depth;
        EXCL[ply] = ttm + 1;
        int v = negamax(board, ks, side, key, ev, (depth - 1) / 2, sb - 1, sb, ply, 0);
        CUTN[ply] = cutn;
        EXCL[ply] = 0;
        if (CNT[1]) return 0;
        if (v < sb) sext = 1;
        else if (sb >= beta) return sb;   /* 다른 수도 beta 넘음(멀티 컷) */
    }
#else
    const int sext = 0;
#endif
    int bik = bikjang(board, ks);
    int *mv = MV[ply];
    int32_t *ms = MS[ply];
    int n = gen_moves(board, side, ks, mv, 0, chk, bik);
#if F_CONT
    int16_t *c1p = (ply > 0 && PREVP[ply - 1] != 0) ? CONTH[(PREVP[ply - 1] + 7) * 90 + PREVM[ply - 1] % 90] : 0;
    int16_t *c2p = (ply > 1 && PREVP[ply - 2] != 0) ? CONTH[(PREVP[ply - 2] + 7) * 90 + PREVM[ply - 2] % 90] : 0;
#endif
    int cm = -1;
#if F_CM
    if (ply > 0 && PREVP[ply - 1] != 0) cm = CMV[PREVP[ply - 1] + 7][PREVM[ply - 1] % 90];
#endif
    for (int i = 0; i < n; i++) {
        int m = mv[i], a = m / 90, b = m % 90, v = board[b];
        if (m == ttm) ms[i] = 10000000;
        else if (ply == 0 && ROOT[m] > 0) ms[i] = 3000000 + ROOT[m];
#if F_CAPH
        else if (v != 0) ms[i] = 2000000 + VAL[iabs(v)] * 100 - VAL[iabs(board[a])] + CAPH[board[a] + 7][b][iabs(v)] / 4;
#else
        else if (v != 0) ms[i] = 2000000 + VAL[iabs(v)] * 100 - VAL[iabs(board[a])];
#endif
        else if (m == KIL[ply][0]) ms[i] = 1900000;
        else if (m == KIL[ply][1]) ms[i] = 1800000;
        else if (m == cm) ms[i] = 1750000;
        else {
            int64_t h = HIS[a][b];
#if F_CONT
            int ck = (board[a] + 7) * 90 + b;
            if (c1p) h += c1p[ck];
            if (c2p) h += c2p[ck];
#endif
            ms[i] = (int32_t)(h < 1700000 ? (h > -1700000 ? h : -1700000) : 1700000);
        }
#if F_SEE
        /* 손해 보는 잡기는 조용한 수 뒤로 */
        if (v != 0 && m != ttm && ms[i] >= 2000000 && VV[iabs(board[a])] > VV[iabs(v)] && !SEE_GE(board, m, 0)) ms[i] -= 3800000;
#endif
    }
    int tq[64], nq = 0, tc[32], nc = 0;   /* 이 마디에서 읽은 조용한 수·잡는 수(기록 깎기용) */
    (void)tq; (void)nq; (void)tc; (void)nc;
    int old_alpha = alpha, best = -INF, bestm = -1, legal = 0, ki = side == 1 ? 0 : 1;
#if P_PHS
    int npc = 0;
    if (!chk && ply > 0 && depth <= 6) for (int q = 0; q < 90; q++) npc += board[q] != 0;
    else npc = 20;
#endif
    /* 배운 표: 이 마디에서 쓸지, 마디 공통 재료는 미리 셈 */
    int lpon = LPX_ON && !ispv && !chk && !weak && ply > 0 && alpha > -MATE + 300 && beta < MATE - 300, pvok = 0, pvv = 0;
    const struct LPX *lx = &LPX_[depth > 10 ? 9 : depth - 1]; const struct LPW *lr = &LP_W[depth > 10 ? 9 : depth - 1]; const float *lb = lr->bb; float la0 = 0.0f, lb0 = 0.0f;
    if (lpon && lx->useb < 0) lpon = 0;   /* 이 깊이는 예전 규칙 */
    if (lpon) {
        if (!lx->useb) lb = lr->bn;
        float f1 = fclip(sev - alpha, -400, 0), f2 = fclip(sev - alpha, 0, 300);
        la0 = lr->a[0] + lr->a[1] * f1 + lr->a[2] * f2 + (improving ? lr->a[8] : 0.0f) + (cutn ? lr->a[9] : 0.0f);
        lb0 = lb[0] + lb[1] * f1 + lb[2] * f2 + (improving ? lb[8] : 0.0f) + (cutn ? lb[9] : 0.0f);
    }
    for (int i = 0; i < n; i++) {
        int bi = i;
        for (int j = i + 1; j < n; j++)
            if (ms[j] > ms[bi]) bi = j;
        int m = mv[bi]; mv[bi] = mv[i]; mv[i] = m;
        int32_t x = ms[bi]; ms[bi] = ms[i]; ms[i] = x;
        int a = m / 90, b = m % 90;
        int cap = board[b], pc = board[a];
        if (excl && m == excl - 1) continue;
#if F_SEE
        /* 얕은 곳: 잡고 잡히면 손해인 잡기, 말을 공짜로 내주는 조용한 수는 안 봄 */
        if (legal > 0 && !ispv && !chk && ply > 0 && best > -MATE + 300 && depth <= 4 && cap != -side
            && m != KIL[ply][0] && m != KIL[ply][1] && (cap == 0 || VV[iabs(pc)] > VV[iabs(cap)])
            && !SEE_GE(board, m, cap ? -TV(9, 100) * depth : -TV(10, 30) * depth * depth))
            continue;
#endif
        int tac = 0;   /* P_SCR: -1 = 아직 안 셈 (버리거나 줄이려 할 때만 셈) */
#if P_SCR
        if (legal > 0 && cap == 0 && !chk && ply > 0 && depth >= 2 && a != b) tac = -1;
#define TACF() (tac < 0 ? (tac = quiet_tactic(board, m, side)) : tac)
#else
#define TACF() 0
#endif
        int lpz = 0, lred = 0; float lzb = 0.0f;
        if (lpon && legal > 0 && cap == 0 && a != b && m != ttm && best > -MATE + 300) {
            /* (A) 두기 전: 형세 · 순서 · 기록만으로 가망이 없으면 버림. 자리 재료(잡히는 자리 · 도망)는 그래도 애매할 때만 셈 */
            int kl = m == KIL[ply][0] || m == KIL[ply][1], hv = x < 0 ? -x : x;
            float fi = flog2((uint32_t)i + 1), hl = flog2((uint32_t)(hv > 200000 ? 200000 : hv) + 1) * 0.2f, hn = x < 0 ? -hl : 0.0f, hp = x > 0 ? hl : 0.0f;
            float za = la0 + lr->a[3] * fi + lr->a[4] * hn + lr->a[5] * hp + (kl ? lr->a[6] : 0.0f) + (m == cm ? lr->a[7] : 0.0f);
            if (za + lr->amax < lx->ta) continue;
            int s0 = SEE_GE(board, m, 0), fl = attacked(board, a, -side);
            za += (s0 ? lr->a[10] : 0.0f) + (fl ? lr->a[11] : 0.0f) + (s0 && fl ? lr->a[12] : 0.0f);
            if (za < lx->ta) continue;
            lzb = lb0 + lb[3] * fi + lb[4] * hn + lb[5] * hp + (kl ? lb[6] : 0.0f) + (m == cm ? lb[7] : 0.0f)
                + (s0 ? lb[10] : 0.0f) + (fl ? lb[11] : 0.0f) + (s0 && fl ? lb[12] : 0.0f);
            if (lx->useb && !pvok) { pvv = -nn_eval_c(ply, -side, key ^ ZS, board) - alpha; pvok = 1; }   /* 쉼 기준 */
            lpz = 1;
        }
        /* 늦은 수 가지치기 · 헛수 가지치기 */
        if (!lpz && legal > 0 && !ispv && !chk && !weak && ply > 0 && cap == 0 && best > -MATE + 300
            && m != KIL[ply][0] && m != KIL[ply][1]) {
#if P_PHS
            if (npc <= 10 && depth >= 2) goto no_prune;           /* 종반: 얕은 끝 말고는 버리지 않음 */
            if (npc >= 26 && depth <= 4 && legal >= (3 + depth * depth) * 3 / 4) continue;   /* 초반: 더 버림 */
#endif
#if F_IMP
            if (depth <= 4 && legal >= (3 + depth * depth) / (improving ? 1 : 2)) continue;
#elif P_FUT
            if (depth <= 6 && legal >= (3 + depth * depth) / (improving ? 1 : 2)) continue;
#elif P_LMP5
            if (depth <= 5 && legal >= 3 + depth * depth) continue;
#elif P_LMPI
            if (depth <= 4 && legal >= (3 + depth * depth) * (improving ? 3 : 2) / 3) continue;
#else
            if (depth <= TV(16, 4) && legal >= TV(11, 3) + depth * depth && !TACF()) continue;
#endif
#if P_FUT
            if (depth <= 6 && sev + 100 + 100 * depth <= alpha) continue;
#elif P_FUTM
            if (depth <= 5 && sev + (depth <= 3 ? 120 * depth : 150 + 120 * depth) <= alpha) continue;
#else
            if (depth <= TV(17, 3) && sev + TV(12, 120) * depth <= alpha && !TACF()) continue;
#endif
#if P_HP
            if (depth <= 3 && x < -TV(13, 150) * depth && m != cm && !TACF()) continue;
#endif
#ifdef DBG_HIS
            { int bkt = x < -100000 ? 0 : x < -10000 ? 1 : x < -1000 ? 2 : x < -100 ? 3 : x < 0 ? 4 : x < 100 ? 5 : x < 1000 ? 6 : x < 10000 ? 7 : x < 100000 ? 8 : 9; DBGH[depth < 4 ? 0 : 1][bkt]++; }
#endif
        }
#if P_PHS
        no_prune:
#endif
        ;
        uint64_t nk = key ^ ZS;
        int nev = ev;
        if (a != b) {
            board[b] = pc; board[a] = 0;
            if (pc == side) ks[ki] = b;
            int bad = in_check(board, side, ks) || (bik && cap != -side && bikjang(board, ks));
            if (bad || cap == -side) {
                board[a] = pc; board[b] = cap;
                if (pc == side) ks[ki] = a;
                if (bad) continue;
                if (ply == 0) { CNT[3] = m; CNT[4] = MATE - 1; }
                return MATE - ply - 1;
            }
            /* 얕은 곳에서 손해 보는 잡기는 안 봄 */
            if (!F_SEE && cap != 0 && !ispv && !chk && ply > 0 && legal > 0 && depth <= 3
                && VAL[iabs(pc)] > VAL[iabs(cap)] + 50 && attacked(board, b, -side)) {
                board[a] = pc; board[b] = cap;
                if (pc == side) ks[ki] = a;
                continue;
            }
            nk ^= Z[pc + 7][a] ^ Z[pc + 7][b];
            if (cap != 0) nk ^= Z[cap + 7][b];
            nev = ev - pv(pc, a) + pv(pc, b) - pv(cap, b);
            acc_move(ply, board, ks, pc, a, b, cap);
        } else {
            acc_copy(ply);
        }
        if (lpz) {   /* (B) 둔 뒤: 평가와 쉼 기준으로 다시 보고 버리거나, 얼마나 줄일지 정함 (평가는 기억표에 남아 아래 마디가 다시 씀) */
            if (in_check(board, -side, ks)) lzb += lb[13];
            if (lx->useb) {
                int cs = -nn_eval_c(ply + 1, -side, nk, board) - alpha, g = cs - pvv;
                lzb += lb[14] * fclip(cs, -300, 0) + lb[15] * fclip(cs, 0, 200) + lb[16] * fclip(g, -200, 0) + lb[17] * fclip(g, 0, 200);
            }
            if (lzb < lx->tb) { board[a] = pc; board[b] = 0; if (pc == side) ks[ki] = a; continue; }
            int zi = (int)((lzb + 8.5f) * 2.0f); if (zi < 0) zi = 0; if (zi > 17) zi = 17;
            lred = lx->r[zi]; if (lred > 0 && depth > 11) lred += (depth - 11) / 3;
        }
        int quiet = cap == 0, sc, ext = m == ttm ? sext : 0;
        /* 적진 잡기 연장(2026-12-14, 우리 것): 차·포·마가 상대 진영 세 줄 안에서 잡으면 한 수 더 읽음
           — 포는 다리가 없으면 못 돌아오고, 깊이 들어가 잡은 말이 갇히는지 끝까지 확인. 켜기 = TV(20,1) */
        if (TV(20, 0) && !ext && cap != 0 && depth <= TV(21, 6) && ply < MAXPLY - 12) {
            int ap = pc < 0 ? -pc : pc, row = b / 9;
            if ((ap == 4 || ap == 5 || ap == 6) && (side == 1 ? row >= 7 : row <= 2)) ext = 1;
        }
        PREVP[ply] = a != b ? pc : 0; PREVM[ply] = m;
        if (legal == 0) {
            CUTN[ply + 1] = ispv ? 0 : !cutn;
            sc = -negamax(board, ks, -side, nk, nev, depth - 1 + ext, -beta, -alpha, ply + 1, 1);
        } else {
            int red = 0;
            if (lpz) {
                red = lred > depth - 2 ? depth - 2 : lred; if (red < 0) red = 0;
            } else if (depth >= 3 && legal >= 2 && quiet && !chk) {
                red = (LMR[depth < 63 ? depth : 63][legal + 1 < 63 ? legal + 1 : 63] * TV(14, 100) + 50) / 100;
                if (ispv) red -= 1;
                if (m == KIL[ply][0] || m == KIL[ply][1]) red -= 1;
                if (ply == 0 && ROOT[m] > 150000) red -= 1;   /* 직감 15%+ 수는 깊게 */
                if (weak || kmild) red -= 1;
#if P_SCR
                if (red > 0 && tac != 0) {   /* 받침 · 멱 수는 덜 줄임 (판은 이미 둔 뒤라 잠깐 되돌려 셈) */
                    if (tac < 0) { board[a] = pc; board[b] = 0; tac = quiet_tactic(board, m, side); board[b] = pc; board[a] = 0; }
                    if (tac) red -= 1;
                }
#endif
#if P_LMRH
                if (!ispv && !improving) red += 1;
                if (x < -100 && m != cm) red += 1;
                else if (x > 1000 && x < 1700000) red -= 1;
#endif
#if P_ROOT == 1
                if (ply == 0) red = 0;
#elif P_ROOT == 2
                if (ply == 0) red /= 2;
#endif
                if (TV(24, 0) && cutn) red += TV(24, 0);
                if (TV(26, 0) && x > -1700000 && x < 1700000 && m != cm) red -= x / TV(26, 0);
                if (red > depth - 2) red = depth - 2;
                if (red < 0) red = 0;
            }
            CUTN[ply + 1] = 1;
            sc = -negamax(board, ks, -side, nk, nev, depth - 1 + ext - red, -alpha - 1, -alpha, ply + 1, 1);
            if (sc > alpha && red > 0 && !CNT[1]) {
                CUTN[ply + 1] = !cutn;
                sc = -negamax(board, ks, -side, nk, nev, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, 1);
            }
            if (sc > alpha && sc < beta && !CNT[1]) {
                CUTN[ply + 1] = 0;
                sc = -negamax(board, ks, -side, nk, nev, depth - 1 + ext, -beta, -alpha, ply + 1, 1);
            }
        }
        legal++;
        if (a != b) {
            board[a] = pc; board[b] = cap;
            if (pc == side) ks[ki] = a;
        }
        if (CNT[1]) return 0;
        if (sc > best) {
            best = sc;
            bestm = m;
            if (sc > alpha) {
                alpha = sc;
                if (ply == 0) { CNT[3] = m; CNT[4] = sc; }
                if (alpha >= beta) {
                    if (quiet) {
                        if (KIL[ply][0] != m) { KIL[ply][1] = KIL[ply][0]; KIL[ply][0] = m; }
                        if (TV(25, 0)) hgrav64(&HIS[a][b], depth * depth * 16 < 1600 ? depth * depth * 16 : 1600); else HIS[a][b] += depth * depth;
#if F_CONT
                        {
                            int cb = depth * depth * 16 < 1600 ? depth * depth * 16 : 1600;
                            if (c1p) hgrav16(&c1p[(pc + 7) * 90 + b], cb);
                            if (c2p) hgrav16(&c2p[(pc + 7) * 90 + b], cb);
                            for (int k = 0; k < nq; k++) {
                                int qa = tq[k] / 90, qb = tq[k] % 90, qk = (board[qa] + 7) * 90 + qb;
                                if (c1p) hgrav16(&c1p[qk], -cb);
                                if (c2p) hgrav16(&c2p[qk], -cb);
                            }
                        }
#endif
#if F_CM
                        if (ply > 0 && PREVP[ply - 1] != 0) CMV[PREVP[ply - 1] + 7][PREVM[ply - 1] % 90] = m;
#endif
#if F_HM
                        /* 먼저 읽고도 못 막은 조용한 수는 깎음 */
                        for (int k = 0; k < nq; k++) { if (TV(25, 0)) hgrav64(&HIS[tq[k] / 90][tq[k] % 90], -(depth * depth * 16 < 1600 ? depth * depth * 16 : 1600)); else HIS[tq[k] / 90][tq[k] % 90] -= depth * depth; }
#endif
                    }
#if F_CAPH
                    {
                        int bonus = depth * depth * 8 < 2000 ? depth * depth * 8 : 2000;
                        if (!quiet) hgrav(&CAPH[pc + 7][b][iabs(cap)], bonus);
                        for (int k = 0; k < nc; k++) {
                            int cmv = tc[k] / 1000, cb = cmv % 90, cpc = tc[k] % 1000 / 8 - 7, ck = tc[k] % 8;
                            hgrav(&CAPH[cpc + 7][cb][ck], -bonus);
                        }
                    }
#endif
                    break;
                }
            }
        }
#if F_HM || F_CONT
        if (quiet && nq < 64) tq[nq++] = m;
#endif
#if F_CAPH
        if (!quiet && nc < 32) tc[nc++] = m * 1000 + (pc + 7) * 8 + iabs(cap);
#endif
    }
    if (legal == 0) return excl ? alpha : -MATE + ply;
    if (excl) return best;
#if F_CORR
    if (cidx >= 0 && iabs(best) < MATE - 300 && (bestm < 0 || board[bestm % 90] == 0)
        && !(best >= beta && best <= sev) && !(best <= old_alpha && best >= sev)) {
        int *c = &CORRH[side == 1 ? 0 : 1][cidx];
        int diff = (best - rawev) * 256, w = depth + 1 < 16 ? depth + 1 : 16;
        int nv = (*c * (256 - w) + diff * w) / 256, lim = TV(19, 100) * 256;
        *c = nv > lim ? lim : (nv < -lim ? -lim : nv);
    }
#endif
    int st = best;
    if (st > MATE - 300) st += ply;
    else if (st < -MATE + 300) st -= ply;
    uint64_t d = tt_pack(bestm, depth, best <= old_alpha ? 2 : (best >= beta ? 1 : 0), st);
    TD[idx] = d;
    TK[idx] = key ^ d;
    return best;
}

/* ───────── 바깥에서 부르는 곳 ───────── */
/* NPS: 초당 판 수(재면서 고침, bind 에서 150000 으로 시작) */

static void setup(const int8_t *board, int side) {
    memcpy(B0, board, 90);
    SIDE0 = side;
    KS0[0] = KS0[1] = -1;
    uint64_t k = 0;
    int ev = 0;
    for (int s = 0; s < 90; s++) {
        int p = board[s];
        if (p == 1) KS0[0] = s;
        if (p == -1) KS0[1] = s;
        if (p) k ^= Z[p + 7][s];
        ev += PV[p + 7][s];
    }
    KEY0 = side == -1 ? k ^ ZS : k;
    EV0 = ev;
}

void jg_hist_clear(void) { GHN = 0; }
void jg_hist_add(const int8_t *board, int side) { hist_key_add(board, side); }

void jg_clear(void) {
    memset(TK, 0, sizeof TK);
    memset(TD, 0, sizeof TD);
    memset(HIS, 0, sizeof HIS);
    memset(ECK, 0, sizeof ECK);
    memset(CMV, 0, sizeof CMV);
    memset(CAPH, 0, sizeof CAPH);
#if F_CONT
    memset(CONTH, 0, sizeof CONTH);
#endif
    QREADY = 0;
}

/* ms>0: 시간(밀리초)  nodes>0: 판 수(시험용, PC와 똑같이). prior: 8100칸(수→1+확률*1e6, 0=없음) 또는 NULL
 * out: [최선 수(-1 없음), 점수(졸=100, 둘 차례 기준), 끝까지 본 깊이, 판 수, 걸린 ms] */
/* 도우미가 건너뛸 깊이(Stockfish 옛 Lazy SMP 표): 일꾼마다 다른 깊이를 먼저 읽어 치환표를 채움 */
static const int SKIP_SIZE[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
static const int SKIP_PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

void jg_search(const int8_t *board, int side, int ms, int nodes, const int32_t *prior, int *out) {
    lpx_setup();
    int hidx = T->helper ? (T->helper - 1) % 20 : -1;
    if (T->helper) { ms = ms * 4 + 2000; nodes = 0; }   /* 도우미는 본 일꾼이 끝낼 때까지(안전용 한도만) */
    setup(board, side);
    if (prior) memcpy(ROOT, prior, sizeof ROOT); else memset(ROOT, 0, sizeof ROOT);
    for (int i = 0; i < MAXPLY; i++) KIL[i][0] = KIL[i][1] = -1;
    CUTN[0] = 0;
    for (int a = 0; a < 90; a++)
        for (int b = 0; b < 90; b++) HIS[a][b] /= 8;
    int8_t b[90];
    int ks[2];
    memcpy(b, B0, 90);
    ks[0] = KS0[0]; ks[1] = KS0[1];
    nn_refresh(0, 0, b, ks); nn_refresh(0, 1, b, ks);
    double t0 = now_s();
    double secs = ms / 1000.0;
    int best = -1, score = 0, done = 0;
    int64_t own = 0;
    for (int d = 1; d <= 40; d++) {
        int64_t left;
        double el = now_s() - t0;
        if (nodes > 0) {
            left = nodes - own;
            DEADLINE = 0;
        } else {
            left = (int64_t)1 << 62;
            DEADLINE = t0 + secs;
        }
        if (d > 1 && (nodes > 0 ? left <= 0 : el >= secs)) break;
        if (hidx >= 0 && d > 1 && ((d + SKIP_PHASE[hidx]) / SKIP_SIZE[hidx]) % 2) continue;
        if (T->helper && __atomic_load_n(&DONE_GEN, __ATOMIC_RELAXED) >= T->gen) break;
        memset(CNT, 0, sizeof CNT);
        CNT[2] = d > 1 ? (left > 2048 ? left : 2048) : ((int64_t)1 << 62);
        CNT[3] = -1;
        if (d == 1) DEADLINE = 0;   /* 1단계는 꼭 끝까지 */
        int sc;
#if F_ASP
        /* 좁은 창: 직전 점수 ±40 안만 먼저 보고, 벗어나면 넓혀서 다시 */
        if (d >= 4 && iabs(score) < MATE - 300) {
            int delta = TV(15, 40), lo = score - delta, hi = score + delta;
            for (;;) {
                sc = negamax(b, ks, side, KEY0, EV0, d, lo, hi, 0, 1);
                if (CNT[1]) break;
                if (sc <= lo) lo = lo - delta > -INF ? lo - delta : -INF;
                else if (sc >= hi) hi = hi + delta < INF ? hi + delta : INF;
                else break;
                delta += delta;
                if (delta > 600) { lo = -INF; hi = INF; }
            }
        } else
#endif
        sc = negamax(b, ks, side, KEY0, EV0, d, -INF, INF, 0, 1);
        own += CNT[0];
        if (CNT[1]) {
            if (CNT[3] >= 0 && best >= 0 && CNT[4] > score) { best = (int)CNT[3]; score = (int)CNT[4]; }
            break;
        }
        if (CNT[3] >= 0) { best = (int)CNT[3]; score = sc; done = d; }
        el = now_s() - t0;
        if (iabs(score) > MATE - 300) break;
        if (!T->helper && nodes <= 0 && el > secs * TV(22, 50) / 100.0) break;   /* 다음 깊이를 시작할지: 쓴 시간이 이 % 넘으면 멈춤 (2026-12-16) */
    }
    double el = now_s() - t0;
    if (!T->helper && el > 0.05) NPS = 0.5 * NPS + 0.5 * own / el;
    DEADLINE = 0;
    out[0] = best; out[1] = score; out[2] = done; out[3] = (int)own; out[4] = (int)(el * 1000);
}

/* 바로 앞 jg_search 판에서 move 를 두면 점수가 thr 이상인가 (PC probe 와 같음) */
int jg_probe(int move, int thr, int depth) {
    int8_t b[90];
    int ks[2];
    memcpy(b, B0, 90);
    ks[0] = KS0[0]; ks[1] = KS0[1];
    int side = SIDE0, ev = EV0, a = move / 90, c = move % 90;
    int cap = b[c], pc = b[a];
    uint64_t nk = KEY0 ^ ZS;
    if (a != c) {
        nk ^= Z[pc + 7][a] ^ Z[pc + 7][c];
        if (cap) nk ^= Z[cap + 7][c];
        ev = ev - pv(pc, a) + pv(pc, c) - pv(cap, c);
        b[c] = pc; b[a] = 0;
        if (pc == side) ks[side == 1 ? 0 : 1] = c;
    }
    nn_refresh(1, 0, b, ks); nn_refresh(1, 1, b, ks);
    memset(CNT, 0, sizeof CNT);
    CNT[2] = (int64_t)(NPS * 0.4) + 20000;
    CNT[3] = -1;
    DEADLINE = 0;
    PATH[0] = KEY0;
    int sc = -negamax(b, ks, -side, nk, ev, depth - 1 > 1 ? depth - 1 : 1, -thr, -thr + 1, 1, 1);
    return !CNT[1] && sc >= thr;
}

#if defined(JG_TEST) && !defined(JG_TEST_NOMAIN)
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    FILE *f = fopen(argc > 1 ? argv[1] : "eng_ref.txt", "r");
    if (!f) { printf("no ref\n"); return 1; }
    static char line[20000];
    int okL = 0, okS = 0, tot = 0;
    while (fgets(line, sizeof line, f)) {
        int8_t b[90];
        char *p = line;
        for (int i = 0; i < 90; i++) b[i] = (int8_t)strtol(p, &p, 10);
        p = strchr(p, '|') + 1;
        int side = (int)strtol(p, &p, 10);
        p = strchr(p, '|') + 1;
        int ref[MAXMV], nr = 0;
        char *bar = strchr(p, '|');
        while (p < bar) {
            char *q;
            long v = strtol(p, &q, 10);
            if (q == p) break;
            if (q > bar) break;
            ref[nr++] = (int)v; p = q;
        }
        p = bar + 1;
        int rb = (int)strtol(p, &p, 10), rs = (int)strtol(p, &p, 10), rd = (int)strtol(p, &p, 10), rn = (int)strtol(p, &p, 10);
        int ks[2] = {-1, -1};
        for (int s = 0; s < 90; s++) { if (b[s] == 1) ks[0] = s; if (b[s] == -1) ks[1] = s; }
        int got[MAXMV];
        int ng = jg_gen_legal(b, side, ks, got);
        /* 정렬 비교 */
        for (int i = 0; i < ng; i++) for (int j = i + 1; j < ng; j++) if (got[j] < got[i]) { int t = got[i]; got[i] = got[j]; got[j] = t; }
        int same = ng == nr;
        for (int i = 0; same && i < ng; i++) same = got[i] == ref[i];
        okL += same;
        jg_clear();
        int out[5];
        jg_search(b, side, 0, 30000, NULL, out);
        int ss = out[0] == rb && out[1] == rs && out[2] == rd && out[3] == rn;
        okS += ss;
        if (!ss || !same) printf("#%d legal %s  C:%d %d %d %d  PC:%d %d %d %d\n", tot, same ? "ok" : "DIFF", out[0], out[1], out[2], out[3], rb, rs, rd, rn);
        tot++;
    }
    printf("legal %d/%d  search %d/%d\n", okL, tot, okS, tot);
    /* 속도: 처음 판 시간 제한 */
    static const char *START = "rnba1abnr/4k4/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/4K4/RNBA1ABNR";
    int8_t b[90]; memset(b, 0, 90);
    const char *codes = "kabnrcp";
    int r = 9, fl = 0;
    for (const char *c = START; *c; c++) {
        if (*c == '/') { r--; fl = 0; continue; }
        if (*c >= '1' && *c <= '9') { fl += *c - '0'; continue; }
        int lower = *c >= 'a';
        int code = (int)(strchr(codes, lower ? *c : *c + 32) - codes) + 1;
        b[r * 9 + fl] = (int8_t)(lower ? -code : code);
        fl++;
    }
    for (int ms = 500; ms <= 2000; ms *= 2) {
        jg_clear();
        int out[5];
        jg_search(b, 1, ms, 0, NULL, out);
        printf("start %dms: move %d score %d depth %d nodes %d took %dms nps %.0f\n", ms, out[0], out[1], out[2], out[3], out[4], out[3] * 1000.0 / (out[4] + 1));
    }
    return 0;
}
#endif

#if !defined(JG_TEST) && !defined(JG_TEST_NOMAIN)
#include <jni.h>
/* Java: NativeEng.search(int[90] 판, 차례 +1/-1, 밀리초, int[8100] 직감 순서(없으면 null), int[5] 결과) */
JNIEXPORT void JNICALL Java_kr_querybot_janggi_NativeEng_search(JNIEnv *env, jclass cls, jintArray jb, jint side,
                                                                jint ms, jintArray jprior, jintArray jout) {
    (void)cls;
    jint bb[90];
    (*env)->GetIntArrayRegion(env, jb, 0, 90, bb);
    int8_t b[90];
    for (int i = 0; i < 90; i++) b[i] = (int8_t)bb[i];
    static int32_t pr[8100];
    if (jprior) (*env)->GetIntArrayRegion(env, jprior, 0, 8100, (jint *)pr);
    int out[5];
    jg_search(b, side, ms, 0, jprior ? pr : NULL, out);
    (*env)->SetIntArrayRegion(env, jout, 0, 5, (jint *)out);
}

JNIEXPORT jboolean JNICALL Java_kr_querybot_janggi_NativeEng_probe(JNIEnv *env, jclass cls, jint move, jint thr, jint depth) {
    (void)env; (void)cls;
    return (jboolean)jg_probe(move, thr, depth);
}
#endif
