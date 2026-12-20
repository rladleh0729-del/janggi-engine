/* 장기 엔진 PC판(윈도 DLL · 리눅스 .so) — jgeng_mt.c 를 그대로 쓰고, 일꾼(스레드)만 OS 스레드로 (2026-12-12)
 * 빌드(윈도): python -m ziglang cc -target x86_64-windows-gnu -O3 -march=x86_64_v3 -shared -o jgeng.dll jgnative.c $SW -DNN_L1=128
 * 빌드(리눅스): python -m ziglang cc -target x86_64-linux-gnu -O3 -march=x86_64_v3 -shared -fPIC -o libjgeng.so jgnative.c -lpthread $SW
 * 파이썬 쪽: janggi-ai/cjang.py (fastjang_y.Engine 과 같은 search() 모양)
 */
#define JG_TEST_NOMAIN
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <time.h>
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
static int jn_clock_gettime(int c, struct timespec *t) {
    static LARGE_INTEGER f;
    LARGE_INTEGER n;
    (void)c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&n);
    t->tv_sec = (time_t)(n.QuadPart / f.QuadPart);
    t->tv_nsec = (long)((n.QuadPart % f.QuadPart) * 1000000000LL / f.QuadPart);
    return 0;
}
#define clock_gettime jn_clock_gettime
#define API __declspec(dllexport)
#else
#include <pthread.h>
#include <time.h>
#define API __attribute__((visibility("default")))
#endif

#include "jgeng_mt.c"

static int8_t NB[90];
static int NOUT[8];
static int NMOVES[MAXMV];

static void kings(const int8_t *b, int *ks) {
    ks[0] = ks[1] = -1;
    for (int s = 0; s < 90; s++) { if (b[s] == 1) ks[0] = s; if (b[s] == -1) ks[1] = s; }
}

static void jn_bind(int i) {
    T = &TPOOL[i];
    T->helper = i;
    T->gen = 0;
    if (T->NPS_ < 1) T->NPS_ = 500000;
}

/* 도우미 스레드: 본 일꾼이 판 gen 을 끝낼 때까지 같은 판을 읽어 치환표를 채움(Lazy SMP) */
struct HArg { int i, side, ms, gen; };
static struct HArg HA[NT_MAX];
#ifdef _WIN32
static DWORD WINAPI helper_main(LPVOID p)
#else
static void *helper_main(void *p)
#endif
{
    struct HArg *a = (struct HArg *)p;
    jn_bind(a->i);
    T->gen = a->gen;
    memcpy(T->WB_, NB, 90);
    jg_search(T->WB_, a->side, a->ms, 0, 0, T->WOUT_);
    return 0;
}

static int GEN = 0;

/* board: 90칸(초 +1~+7, 한 -1~-7), side 1=초 -1=한, ms 시간(0이면 nodes), prior 8100칸 또는 NULL,
 * threads 일꾼 수(1~8), out: [최선 수, 점수, 깊이, 판 수(본 일꾼), ms, 모든 일꾼 판 수] */
API void jn_search(const int8_t *board, int side, int ms, int nodes, const int32_t *prior, int threads, int *out) {
    if (threads < 1) threads = 1;
    if (threads > NT_MAX) threads = NT_MAX;
    if (nodes > 0) threads = 1;
    memcpy(NB, board, 90);
    if (!QREADY) { jn_bind(0); int ks[2]; kings(NB, ks); nn_refresh(0, 0, NB, ks); }   /* 가중치 정수판 먼저 만듦 */
    GEN++;
#ifdef _WIN32
    HANDLE th[NT_MAX];
#else
    pthread_t th[NT_MAX];
#endif
    for (int i = 1; i < threads; i++) {
        HA[i].i = i; HA[i].side = side; HA[i].ms = ms; HA[i].gen = GEN;
#ifdef _WIN32
        th[i] = CreateThread(NULL, 4 << 20, helper_main, &HA[i], 0, NULL);
#else
        pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 4 << 20);
        pthread_create(&th[i], &at, helper_main, &HA[i]);
#endif
    }
    jn_bind(0);
    jg_search(NB, side, ms, nodes, prior, NOUT);
    __atomic_store_n(&DONE_GEN, GEN, __ATOMIC_RELAXED);
    int64_t total = NOUT[3];
    for (int i = 1; i < threads; i++) {
#ifdef _WIN32
        WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]);
#else
        pthread_join(th[i], NULL);
#endif
        total += TPOOL[i].CNT_[0];
    }
    for (int k = 0; k < 5; k++) out[k] = NOUT[k];
    out[5] = (int)(total > 2000000000 ? 2000000000 : total);
}

API float *jn_nn(void) { return NNW; }
API int jn_nn_total(void) { return NN_TOTAL; }
API int jn_l1(void) { return NN_L1; }
API void jn_clear(void) { jn_bind(0); jg_clear(); }
API void jn_hist_clear(void) { jg_hist_clear(); }
API void jn_hist_add(const int8_t *board, int side) { jg_hist_add(board, side); }
API int jn_legal(const int8_t *board, int side, int *out) { int8_t b[90]; int ks[2]; memcpy(b, board, 90); kings(b, ks); return jg_gen_legal(b, side, ks, out); }
API int jn_probe(int move, int thr, int depth) { jn_bind(0); return jg_probe(move, thr, depth); }
API int jn_static_eval(const int8_t *board, int side) { int8_t b[90]; int ks[2]; memcpy(b, board, 90); kings(b, ks); jn_bind(0); nn_refresh(0, 0, b, ks); nn_refresh(0, 1, b, ks); return nn_eval(0, side, b); }
#ifdef TUNABLE
API void jn_tune(int i, int v) { if (i >= 0 && i < 32) { TUNE[i] = v; TUNE_SET[i] = 1; } }
#endif
