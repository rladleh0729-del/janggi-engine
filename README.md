# 장기 엔진 작업 (janggi-engine)

장기 AI 엔진(C, NNUE 신경망)의 **시험 대국**과 **탐색 숫자 자동 조율(SPSA)** 을 GitHub Actions 여러 대에서 나눠 돌리는 저장소예요.

- `engine/` — 엔진 C 소스 (`jgnative.c` 가 `jgeng_mt.c` 를 포함). `-DTUNABLE` 로 빌드하면 탐색 숫자 18개를 `jn_tune(번호, 값)` 으로 바꿀 수 있어요.
- `work.py` — 어디서나 도는 작업 프로그램. `spsa`(숫자 조율) · `match`(대국).
- `nets/y1.bin` — 우리 신경망(Y1). `nets/janggi-9991472750de.nnue` — Fairy-Stockfish 공식 장기 NNUE(상대 엔진용, 원 배포처 Fairy-Stockfish).
- `.github/workflows/work.yml` — Actions 탭에서 실행(대수·인수 지정). 결과는 각 대의 `out-<번호>` 산출물.

쿼리봇 장기: https://querybot.kr/games/janggi
