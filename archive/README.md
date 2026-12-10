# TP_AS26 개발 이력

[현재 README](../README.md) · [이전 실험과 그림](experiments.md) · [커밋 메시지 원문](commits.txt) · [전체 경로 대조표](operators.csv) · [원격 참조 목록](refs.txt)

추가 실험에는 v10F와 OP3 후보 두 개의 10회·50회 비교, 타일 기반 후보 실험, 시작 배치와 회차별 로그를 정리했습니다. [OP3 후보 비교와 최종 제출 코드](op3-comparison/README.md)

## 보관 범위

10차 F 배포 커밋 `d5c63b10`까지 GitHub에서 조회한 브랜치 4개와 PR 4개의 head에서 도달 가능한 커밋 19개를 담았습니다. 병합 커밋도 포함합니다. 각 커밋 링크에서 그 시점의 전체 파일과 변경 내역을 볼 수 있습니다.

- 각 커밋의 전체 트리에서 `sa_operators.py`와 `baseline_sa_operators.py`를 조사했습니다. 실험 폴더를 포함한 266개 경로 기록을 Git blob 해시로 대조해 서로 다른 원본 12개를 [operators](operators/)에 한 번씩 보관했습니다. 파일명은 비교하기 쉽도록 통일했으며 원래 경로와 전체 해시는 [operators.csv](operators.csv)에 있습니다.
- [readmes](readmes/)에는 서로 다른 루트 README 9개를 원문으로 저장했습니다. 파일명은 처음 수집한 커밋의 앞 8자리입니다. 당시의 상대 경로를 그대로 보존하기 위해 텍스트로 열립니다.
- 초기 실험용 [continue](operators/e8afe64324/sa_operators.py), [diverse](operators/c1e58bdaf5/sa_operators.py), [energy](operators/8dfafdd8f4/sa_operators.py), [peak](operators/aab8029958/sa_operators.py)와 [공식 baseline](operators/5f9e2a1a79/sa_operators.py)도 포함합니다.
- 과거 실험 폴더는 기존 재현 경로를 유지했습니다. [초기 DSE 기록](../term_project_dse/dse_out/) · [12월 3일 실험](../dec03_followup/) · [7차 자료](results-v7/) · [8차 자료](results-v8/)
- [9차 B](v10f/9b.py)는 성능 비교를 위해 추가한 로컬 실험 버전입니다. 아래 Git 커밋 수에는 포함되지 않습니다.

## 10차 실험 자료

[조건별 비교](v10f/pairs.csv) · [수렴 이력](v10f/trace.csv) · [A~F 후보 평가](v10f/summary.csv) · [F와 9차 B의 18개 비교](v10f/pairs10f.csv)

각 LG를 독립적으로 실행했습니다. 10회 실험은 모델마다 자동 생성된 LG 3개를 모두 포함합니다. 100회 실험은 서로 다른 연산 조합에서 장기 탐색을 관찰하도록 구성했습니다. 두 실험은 온도 일정과 시작 조건이 달라 별도로 집계합니다. 10회 실험의 10F 행은 9차 B와 같은 경로의 기록이며 별도 실행으로 중복 집계하지 않습니다.

| 100회 조건 | 모델 | 그룹 | 시드 | 10F vs 이전 main | 10F vs 9차 B |
|---|---|---|---:|---:|---:|
| test0 | BERT-block | 과제 Group A | 106120 | +36.44% | +4.60% |
| test1 | BERT-small | QKV | 106121 | +8.67% | −0.21% |
| test2 | BERT-block | Attention | 106122 | +10.38% | +6.79% |
| test3 | ViT-small | FFN | 106123 | +1.14% | 0.00% |
| test4 | Qwen2-0.5B | Softmax 및 출력 투영 | 106124 | +8.51% | 0.00% |
| test5 | Qwen2-0.5B | Gated FFN | 106125 | +0.41% | 0.00% |

`pairs.csv`의 `main`은 `ee249d5b`, `first`는 `0b432e81`, `random`은 공식 무작위 정책입니다. `workspace`는 실험 당시 컨테이너 경로입니다. `summary.csv`에서 short는 10회, long과 blind는 서로 다른 시드의 30회, full과 holdout은 서로 다른 시드의 100회입니다. holdout 결과도 후보 선택에 사용했습니다.

A는 다차원 타일 중첩과 실패 기억, B는 실패 기억, C는 LG 내부 최장 의존 경로, D는 출력 차원 수에 따른 추정 방식 전환을 시험했습니다. E는 정체 후 선택 폭을 넓혔고 F는 OP0와 OP1의 반복 실패만 제한했습니다. 100회 holdout에서 E의 최대 악화폭은 11.05%, F는 0.21%였습니다. 이 차이와 평균 개선율을 함께 고려해 F를 채택했습니다.

## 커밋별 원본

병합 관계를 보존하는 위상 순서입니다. 코드 열은 해당 커밋의 `term_project_dse/sa_operators.py`입니다.

| 커밋 | 변경 내용 | 정책 | README |
|---|---|---|---|
| [0b432e81](https://github.com/Dongjoon-park/TP_AS26/commit/0b432e811d470848ed907a3b8a612cc6a20fbd44) | Archive TP_AS26 project files | [코드](operators/e8afe64324/sa_operators.py) | [문서](readmes/0b432e81.md.txt) |
| [8b3bfaf4](https://github.com/Dongjoon-park/TP_AS26/commit/8b3bfaf402cd1c02b55bac7d11aac073707fd9a4) | Use the December 3 policy for collaboration and link measured results | [코드](operators/8dfafdd8f4/sa_operators.py) | [문서](readmes/8b3bfaf4.md.txt) |
| [342b3b3b](https://github.com/Dongjoon-park/TP_AS26/commit/342b3b3b3a08c673248b861608e69e803f38e493) | Improve OP3 partition and DRAM placement using shared link load | [코드](operators/55c1b32c8f/sa_operators.py) | [문서](readmes/8b3bfaf4.md.txt) |
| [e7a32b03](https://github.com/Dongjoon-park/TP_AS26/commit/e7a32b03b91f2a859396cd14c2f4d3e1da300877) | Merge pull request #1 from Dongjoon-park/codex/op3-axis-gate | [코드](operators/55c1b32c8f/sa_operators.py) | [문서](readmes/8b3bfaf4.md.txt) |
| [d6796d33](https://github.com/Dongjoon-park/TP_AS26/commit/d6796d33aa5d9eafca212a3318c37d05150425a2) | 4차 SA 탐색에서 거절된 후보의 반복 평가를 줄이고 README에 결과 요약 | [코드](operators/c1bdd28b2f/sa_operators.py) | [문서](readmes/d6796d33.md.txt) |
| [1ef8d432](https://github.com/Dongjoon-park/TP_AS26/commit/1ef8d432d7b77a7466dcb34b89aadbb973c5025c) | Update README.md | [코드](operators/c1bdd28b2f/sa_operators.py) | [문서](readmes/1ef8d432.md.txt) |
| [2ca9c3f0](https://github.com/Dongjoon-park/TP_AS26/commit/2ca9c3f0be0f60e1d02109670e79df6c8dcbed65) | OP2 코어 이동 시 전송량에 따라 링크 혼잡과 에너지 비용 반영 | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/1ef8d432.md.txt) |
| [75b837ad](https://github.com/Dongjoon-park/TP_AS26/commit/75b837ad040df719e9f79c0ac667a785dea0b39f) | README에 4차·7차 17개 조건 비교와 NetTLM 링크별 전송 시각 추가 | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/75b837ad.md.txt) |
| [6a78a291](https://github.com/Dongjoon-park/TP_AS26/commit/6a78a291e89fb74d03abe5354aab78d6fd82a278) | Update README.md | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/6a78a291.md.txt) |
| [971a038e](https://github.com/Dongjoon-park/TP_AS26/commit/971a038eae70ff61fef0824bf67f5697d45b6182) | Update README.md | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/971a038e.md.txt) |
| [e72353ef](https://github.com/Dongjoon-park/TP_AS26/commit/e72353ef2169dcee0b74ec71ccb65fd0cce9b060) | Avoid repeating rejected OP4 moves from the same placement | [코드](operators/c6d54276fa/sa_operators.py) | [문서](readmes/8b3bfaf4.md.txt) |
| [e4f77b92](https://github.com/Dongjoon-park/TP_AS26/commit/e4f77b925f2e36bb22673d9c7f008c2742b14cda) | Merge pull request #2 from Dongjoon-park/codex/op4-no-repeat | [코드](operators/c6d54276fa/sa_operators.py) | [문서](readmes/8b3bfaf4.md.txt) |
| [580ce87c](https://github.com/Dongjoon-park/TP_AS26/commit/580ce87cff6c0f4adbc4f9c392405e714583c1d1) | main의 OP4 변경을 통합하고 검증한 7차 채택 확률 조건 유지 | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/971a038e.md.txt) |
| [2e194bae](https://github.com/Dongjoon-park/TP_AS26/commit/2e194baed4eda39f31cef5b67b7577678ee1f6d3) | 공식 모델 16종의 초기 대비 EDP 감소율과 32개 실행 결과 추가 | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/2e194bae.md.txt) |
| [62908d1f](https://github.com/Dongjoon-park/TP_AS26/commit/62908d1f97fd18ea8867ac8d87ab45445ce0069c) | Merge pull request #3 from Dongjoon-park/pdj | [코드](operators/eea5f4dd85/sa_operators.py) | [문서](readmes/2e194bae.md.txt) |
| [bcfb8c54](https://github.com/Dongjoon-park/TP_AS26/commit/bcfb8c54bfc89362836358fd968fbcb303928ed2) | OP0~OP4 후보 선택 개선 및 공식 16개 모델의 7차 대비 EDP 비교 | [코드](operators/d8c42584ee/sa_operators.py) | [문서](readmes/bcfb8c54.md.txt) |
| [efa6f262](https://github.com/Dongjoon-park/TP_AS26/commit/efa6f2628c6eb4c2a3c6c4b022d4b0d922697b94) | Merge pull request #4 from Dongjoon-park/pdj | [코드](operators/d8c42584ee/sa_operators.py) | [문서](readmes/bcfb8c54.md.txt) |
| [ee249d5b](https://github.com/Dongjoon-park/TP_AS26/commit/ee249d5b6f8d20f484c2649d2dc2afa9ad607bfd) | Rank OP3 partition changes jointly by estimated traffic and EDP | [코드](operators/ab7105e97d/sa_operators.py) | [문서](readmes/bcfb8c54.md.txt) |
| [d5c63b10](https://github.com/Dongjoon-park/TP_AS26/commit/d5c63b104cc7b162e37a355a00f0162a973bf4a7) | Apply tested v10F SA policy with late split and core-swap diversification | [코드](operators/33f09f74ea/sa_operators.py) | [문서](readmes/bcfb8c54.md.txt) |
