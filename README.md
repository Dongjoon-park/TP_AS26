# TP_AS26 · 8차 탐색 결과

공식 36코어·12 DRAM에서 16개 모델을 각각 두 조건으로 실행했습니다. 동일한 초기 LP-SM과 시드로 후보를 10개씩 평가한 결과, **8차의 최저 EDP는 7차보다 평균 3.92% 낮았습니다.** 32개 조건 중 18개 개선, 9개 동률, 5개 악화로 감소율 중앙값은 0.058%였습니다.

| 조건 | 평균 EDP 감소율 | 개선 / 동률 / 악화 |
|---|---:|---:|
| 첫 그룹 | 4.13% | 8 / 5 / 3 |
| 무작위 그룹 | 3.71% | 10 / 4 / 2 |

OP0·OP2는 분할 때문에 여러 코어가 같은 입력을 읽는 비용을 추정합니다. OP1·OP4는 예상 비용이 감소하는 교환과 이동을 우선하며, OP3는 같은 배치에서 거절된 텐서 대신 다른 텐서를 먼저 검토합니다. 탐색 후반에는 추정 비용이 비슷하다고 보는 범위를 좁혔습니다.

Qwen2-0.5B 첫 그룹에서 42.05% 개선됐고 BERT-small 첫 그룹에서는 4.58% 악화됐습니다. 7차 기록을 개선에 활용했으므로 기존 조건에 대한 재평가입니다. 아래 7차 실험과 동일한 Qwen3-0.6B 초기 배치 보정을 적용했습니다.

[32개 조건별 비교 CSV](results-v8/paired.csv)에서 `result`는 첫 그룹, `random`은 무작위 그룹입니다. `gain_pct`는 100 × (1 − 8차 최저 EDP / 7차 최저 EDP)입니다.

---

# TP_AS26 · 7차 LP-SM 탐색 결과

공식 하드웨어 **36코어·12 DRAM**에서 제공된 모델 프리셋 16개를 각각 두 조건으로 실행했습니다. 32개 조건 모두 초기 배치보다 낮은 EDP를 찾았습니다. **초기 EDP 대비 평균 감소율은 27.37%**였고, 중앙값은 22.73%였습니다.

![공식 16개 모델의 첫 그룹과 무작위 그룹에서 초기 EDP 대비 감소율 비교](results-v7/edp16.png)

첫 그룹은 평균 **28.70%**, 무작위 그룹은 평균 **26.04%** 감소했습니다. GPT-2 XL은 첫 그룹에서 46.29%, 무작위 그룹에서 4.49% 감소했습니다. 같은 모델에서도 그룹과 시작 배치에 따라 탐색 성과가 크게 달라졌습니다.

### 그래프 읽는 법

- **파란색**은 각 모델의 첫 그룹입니다. 시드 1207로 초기 배치를 생성하고 SA 시드 0으로 해당 배치에서 시작했습니다.
- **초록색**은 나머지 그룹 중 하나를 무작위로 뽑고 모델별로 다른 시드를 적용한 결과입니다. Qwen3-0.6B는 자동 생성된 분할이 R4 규칙을 위반해 초기 배치에서 코어 하나를 `matmul_1`에서 `out_proj`로 옮겼습니다. 총 코어 수는 36개입니다.
- 각 실행에서 한 레이어 그룹의 후보를 10개씩 평가했습니다. 막대는 `100 × (1 − 최저 EDP / 초기 EDP)`이며 길수록 감소 폭이 큽니다. 전체 평균은 32개 조건을 동일하게 가중했습니다. [모델별 초기·최저 EDP, 그룹, 시드 및 지연·에너지](results-v7/official-16.csv)

---

## 4차와 7차 비교 실험

아래 그래프는 별도 실험에서 동일한 초기 배치로 두 버전을 비교한 결과입니다. 17개 조건에서 7차의 최저 EDP는 4차보다 평균 **1.40%** 낮았습니다. 7개 조건에서 개선됐고 10개는 동률이었습니다.

### 7차의 코어 이동 후보 선정

- Core 이동에 따른 기존 트래픽 재분배 예측
- XY Routing 기반 링크별 혼잡도 계산
- Multicast의 공유 경로 반영
- NoC·NoP 전송 에너지 변화 추정
- 예상 통신 비용을 활용한 이동 Core 및 삽입 위치 선정

![모델별 평균 EDP 감소율과 BERT-small 시드 8171의 4차·7차 수렴 곡선](results-v7/comparison.png)

## 코어 이동 후보를 고르는 방법

- **[4차](https://github.com/Dongjoon-park/TP_AS26/blob/1ef8d432d7b77a7466dcb34b89aadbb973c5025c/term_project_dse/sa_operators.py)**는 현재 배치에서 거절된 선택의 반복을 줄였습니다. 레이어 간 코어 이동(OP2)에서는 받는 레이어의 코어까지 거리와 칩렛 경계 통과 횟수를 기준으로 이동할 코어와 삽입 위치를 골랐습니다.
- **[7차](https://github.com/Dongjoon-park/TP_AS26/blob/2e194bae/term_project_dse/sa_operators.py)**는 같은 방향의 이동이 채택 확률 5% 이하로 두 번 거절되면 다른 레이어 쌍을 우선합니다. 평균 전송량이 16패킷 이상이면 기존 트래픽이 새 분할에 어떻게 나뉠지 추정하고, 링크 혼잡과 전송 에너지 변화를 함께 평가합니다. 작은 전송에서는 4차의 거리 기준을 사용합니다.

## 실험 조건과 결과

각 시드에서 동일한 초기 LP-SM과 후보 평가 횟수를 사용했습니다. 시뮬레이터가 측정한 지연 시간과 에너지의 곱이 EDP이며, 낮을수록 좋습니다. 각 조건의 감소율은 `100 × (1 − 7차 최저 EDP / 4차 최저 EDP)`로 계산했고, 17개 감소율에 같은 가중치를 적용했습니다. [시드별 원본 수치](results-v7/results.csv)

| 모델 · 레이어 그룹 | 코어 / DRAM | NoP 주기 | 시드 수 | 시드당 평가 | 평균 EDP 감소율 |
|---|---:|---:|---:|---:|---:|
| BERT-small · Q/K/V 투영 | 16 / 8 | 4 ns | 4 | 40회 | **5.04%** |
| ViT-small · 출력 투영 및 FFN | 24 / 8 | 3 ns | 4 | 32회 | **0.90%** |
| BERT-block · 그룹 A | 36 / 12 | 2 ns | 2 | 32회 | 0.00% |
| Tiny BERT · 축소 attention | 12 / 4 | 5 ns | 7 | 100회 | 0.00% |

## 시뮬레이터로 본 배치 차이

BERT-small 시드 8171에서 4차는 15회차에 최저 EDP를 기록했습니다. 7차는 21회차에 4차 기록을 넘어섰고, 23회차에 **10.44% 낮은 EDP**를 기록했습니다. 두 배치를 NetTLM에서 각각 다시 실행해 아래 지연 시간과 에너지를 확인했습니다.

| 최저 EDP 배치 | 지연 시간 | 에너지 | EDP |
|---|---:|---:|---:|
| 4차 | 14,776 ns | 0.076441 mJ | 1,129.49 mJ·ns |
| 7차 | 13,992 ns | 0.072293 mJ | 1,011.52 mJ·ns |

| 4차 · 시드 8171 | 7차 · 시드 8171 |
|:---:|:---:|
| ![4차 링크별 마지막 전송 시각](results-v7/rev406.png) | ![7차 링크별 마지막 전송 시각](results-v7/adapt7.png) |

화살표는 전송 방향을, 색은 각 링크에서 마지막 데이터 단위(flit)가 전송된 시각을 나타냅니다. 진한 빨간색일수록 늦게까지 전송이 이어졌습니다. 두 그림의 색상 범위는 오른쪽 범례에서 각각 확인할 수 있습니다.

---

## 실험 기록

| 날짜 | 시작 배치 | 최저 EDP (mJ·µs) | 자료 |
|---|---|---:|---|
| 11월 30일 | 공식 및 무작위 초기 배치 3개 | 12.0500 | [결과](term_project_dse/dse_out/codex_routing_100/summary.csv) |
| 12월 3일 | 11월 30일 최고 배치 | 11.6275 | [이력](dec03_followup/energy/measured/run_01_seed0/history.csv) · [최종 배치](dec03_followup/energy/measured/best_LP-SM.json) · [원본 로그](dec03_followup/energy/measured/run_01_seed0/best_logs) |

![12월 3일 EDP 수렴](dec03_followup/energy/measured/figures/convergence.png)

## 실행 환경

저장소 루트가 컨테이너의 /project입니다. 공식 이미지로 새 컨테이너를 실행한 뒤 호스트에서 작업 파일을 복사합니다.

~~~sh
docker run -dit --name as26-team sdlshinyoungkim/tp_as26@sha256:8dc371b9cfd205a41b0874d339256c725812d4d0ceb277783848e66a4acf8ffc bash
docker cp term_project_dse/sa_operators.py as26-team:/project/term_project_dse/sa_operators.py
docker exec -w /project/term_project_dse as26-team python3 check_fixed_regions.py
docker exec -w /project/term_project_dse as26-team python3 run_dse.py --workspace ../workspaces/manual/TP_AS26 --seeds 0 --iters 100 --save-lp-sm
~~~

위 명령은 공식 초기 배치에서 시작합니다. 12월 3일 실험을 재현하려면 새 컨테이너에서 아래 명령으로 별도 시작 배치를 준비합니다.

~~~sh
docker exec -w /project as26-team cp -r workspaces/manual/TP_AS26 workspaces/manual/replay
docker cp dec03_followup/energy/measured/run_01_seed0/initial_LP-SM.json as26-team:/project/workspaces/manual/replay/stage_4_simulation/LP-SM.json
docker exec -w /project/term_project_dse as26-team python3 run_dse.py --workspace ../workspaces/manual/replay --seeds 0 --iters 18 --save-lp-sm --save-profiles
~~~

새 결과를 공유하려면 docker cp로 결과 폴더를 저장소에 복사한 뒤 커밋하고 push합니다.

---

# NetTLM-DSE Docker 사용 가이드

이 컨테이너에는 NetTLM-DSE 실행 환경이 미리 설치되어 있습니다.

- TLM 시뮬레이터 실행 파일: `/project/build/bin/tlm_sim` (SystemC 2.3.3 runtime 포함)
- Python 환경: PyTorch(CPU), pandas, matplotlib 등
- 모델 preset: `/project/presets/models/`
- 하드웨어 preset: `36core_12dram` (`/project/presets/hardware/36core_12dram.json`)

이미지 버전, git commit, 시뮬레이터 hash는 다음 명령으로 확인합니다. 결과를 비교하거나 질문할 때 함께 알려 주세요.

```bash
cat /project/VERSION
```

---

## 첫 번째 실험

```bash
./run_manual.sh all --model bert-block --hardware 36core_12dram --workspace my_first_test
```

결과는 `workspaces/manual/my_first_test/`에 생성됩니다. 초기 LP-SM은 실행할 때마다 무작위로 정해집니다. 매뉴얼 예제와 같은 LP-SM으로 시작하려면 `--init-lp-sm reference`를 붙입니다([초기 LP-SM과 결과 재현](#초기-lp-sm과-결과-재현) 참고).

| 경로 | 내용 |
|---|---|
| `stage_1_setup/graph.json` | 신경망 graph |
| `stage_3_layer_grouping/layer_group_*.json` | layer group별 graph |
| `stage_4_simulation/LP-SM.json` | layer partitioning과 core/DRAM 배치 (mapping) |
| `stage_4_simulation/pass_info.json` | LP-SM에서 생성한 traffic schedule (시뮬레이터 입력) |
| `stage_4_simulation/stage_result.json` | latency(ns), energy(mJ) 등 결과 요약 |
| `stage_4_simulation/logs/layer_group_*/` | flowID.csv, link_load.csv, router/ 등 시뮬레이션 로그 |
| `stage_4_simulation/plots/` | 시각화 결과 (PNG). 파일명 끝의 `LG0`, `LG1`, ...은 layer group 번호 (TP_AS26 workspace는 `LGA`) |

`plots/`의 layer mapping 그림은 layer group마다 두 장입니다.
- `layer_mapping_LG*.png`: router마다 logical id → physical id
- `layer_mapping_partition_LG*.png`: router마다 `layer 이름[partition 번호]` → router id

`link_load.csv`의 `bandwidth(GB/s)`는 link 자체의 bandwidth입니다. DRAM과 router 사이 link(`(DRAMn)->(Routern.Li)`, `(Routern.Lo)->(DRAMn)`)도 NoC link이므로 NoC clock 기준(32 GB/s)입니다. DRAM 안에서 DRAM channel에 접근하는 bandwidth는 DRAM clock으로 정해집니다.

`logs/layer_group_*/router/`의 router별 로그는 종류별 폴더에 있습니다.
- `flit_trace/router_N.csv`: router를 지나는 flit 기록 (시간, from, to, in/out, flit 종류, flow)
- `port_stats/router_N_port_stats.csv`: 1000 ns 구간마다 output port(`Lo`, `N`, `E`, `S`, `W`)로 나간 flit 수를 flow별로 기록. 구간 길이는 `DSE_STATS_WINDOW_NS`(ns)로 바꿉니다.
- `buffer/router_N_buf.csv`: buffer 점유 기록. `SDL_BUF_LOG=1`일 때만 만들며, 켜면 시뮬레이션이 몇 배 느려집니다.

`SDL_LOG_SILENT=1`이면 `router/flit_trace/`, `router/buffer/`, `d2d_station/` 로그를 만들지 않습니다. `port_stats/`는 `SDL_LOG_SILENT`와 상관없이 만들며, 끄려면 `DSE_STATS_WINDOW_NS=0`을 줍니다.

---

## 사용 가능한 옵션

```bash
ls presets/models/      # --model 값 (예: bert-block, bert-base, vit-block, gpt2-small-block)
./run_manual.sh --help
```

`--hardware`는 `36core_12dram`을 사용합니다.

### 단계별 실행

```bash
./run_manual.sh setup --model bert-block --hardware 36core_12dram --workspace step_test
./run_manual.sh filter_graph --workspace step_test
./run_manual.sh layer_grouping --workspace step_test
./run_manual.sh simulation --workspace step_test
```

`LP-SM.json`을 직접 수정한 뒤에는 simulation 단계만 다시 실행합니다. `--overwrite`는 수정한 `LP-SM.json`을 유지하고, `pass_info.json`과 로그·plot을 다시 만듭니다.

`LP-SM.json`의 `logical_ids`는 layer mapping 그림에 표시하는 번호이며, 시뮬레이션은 `router_ids`와 `partition_dims`만 사용합니다. `router_ids`를 고칠 때 `logical_ids`는 그대로 두어도 됩니다.

```bash
./run_manual.sh simulation --workspace step_test --overwrite
```

### Workspace 관리

```bash
./run_manual.sh list
./run_manual.sh status --workspace my_first_test
./run_manual.sh delete --workspace my_first_test --confirm
./run_manual.sh all --model bert-block --hardware 36core_12dram --workspace my_first_test --overwrite
```

---

## 초기 LP-SM과 결과 재현

`all`과 `layer_grouping`은 `stage_4_simulation/LP-SM.json`(초기 LP-SM)을 자동으로 만듭니다. 만드는 방식은 `--init-lp-sm`으로 고릅니다.

| `--init-lp-sm` | 내용 |
|---|---|
| `random` (기본값) | 연산별 core 개수는 roofline 기준으로 정하고, partition_dims와 core/DRAM 위치는 seed로 무작위로 정합니다 |
| `reference` | `router_ids`와 `partition_dims`가 매뉴얼 예제(bert-block, 36core_12dram)와 같은 LP-SM입니다. 항상 같습니다 |

- `random`에서 `--seed`를 생략하면 실행할 때마다 새 seed를 뽑습니다. 사용한 seed는 layer_grouping 단계 출력(`✓ Initial LP-SM: random, seed ...`)과 `LP-SM.json`의 `_meta.seed`에 남습니다.
- 같은 이미지 tag에서 같은 seed를 주면 어느 PC에서든 같은 LP-SM과 같은 시뮬레이션 결과가 나옵니다.

```bash
# 매뉴얼 예제와 같은 LP-SM
./run_manual.sh all --model bert-block --hardware 36core_12dram --workspace example --init-lp-sm reference

# seed 99로 만든 LP-SM (다른 사람과 같은 결과를 보려면 같은 seed를 사용)
./run_manual.sh all --model bert-block --hardware 36core_12dram --workspace exp_seed99 --seed 99
```

---

## 텀프로젝트 SA-DSE (TP_AS26)

`/project/term_project_dse/`에서 layer group 하나의 LP-SM을 simulated annealing으로 최적화합니다.
수정하는 파일은 `term_project_dse/sa_operators.py` 하나이고, 자세한 내용은 `term_project_dse/README.md`에 있습니다.

```bash
cd /project/term_project_dse
python3 check_fixed_regions.py                                  # 편집 규칙 검사
python3 run_dse.py --workspace ../workspaces/manual/TP_AS26 --runs 4 --iters 100 --jobs 4
```

결과(최고 LP-SM, run별 history, figure)는 `/project/term_project_dse/dse_out/<objective>_<시각>/`에 저장됩니다.

---

## 결과 백업

컨테이너를 삭제하면 컨테이너 안의 결과도 함께 삭제됩니다.

호스트 터미널에서 결과를 복사합니다.

```bash
docker cp nettlm-dse:/project/workspaces ./nettlm_results
docker cp nettlm-dse:/project/term_project_dse/dse_out ./nettlm_dse_out      # 텀프로젝트 DSE 결과
```

VS Code에서 파일을 우클릭한 뒤 **Download...**를 선택해도 됩니다.

처음부터 named volume을 붙여 컨테이너를 만들면, 컨테이너를 지워도 `workspaces/`가 volume에 남습니다.

```bash
docker run -dit --name nettlm-dse -v nettlm-ws:/project/workspaces sdlshinyoungkim/tp_as26:latest bash
```

---

## 폴더 구조

```
/project/
├── VERSION                # 이미지 버전, git commit, 시뮬레이터 hash
├── run_manual.sh          # Manual pipeline
├── build/bin/tlm_sim      # TLM 시뮬레이터 (실행 파일)
├── presets/
│   ├── models/            # 모델 preset
│   └── hardware/          # 36core_12dram.json
├── scripts/run_manual.py
├── nettlm_dse/            # Python framework
├── term_project_dse/      # 텀프로젝트 SA-DSE (sa_operators.py만 편집)
└── workspaces/manual/     # Manual pipeline 결과
```

---

## 문제 해결

```bash
cat /project/VERSION                        # 이미지 버전 확인
ls -la build/bin/tlm_sim /opt/systemc/lib-linux64/
python3 -c "import torch, pandas, pydantic; print(torch.__version__)"
```

큰 모델(예: bert-base)은 layer group 하나의 시뮬레이션에 몇 분이 걸립니다. 이 이미지는 시간 제한을 1시간(`NETTLM_SIM_TIMEOUT=3600`, 초 단위)으로 두며, `0`이면 제한이 없습니다.

```bash
NETTLM_SIM_TIMEOUT=0 ./run_manual.sh simulation --workspace my_first_test --overwrite
```

`LP-SM.json`을 고친 뒤 simulation이 `LP-SM.json would drop traffic`으로 멈추면, 출력에 나온 node의 배치를 고칩니다.
- compute node와 tensor node는 `router_ids` 개수가 partition 개수(`partition_dims`의 곱)와 같아야 합니다.
- `router_ids`가 비어 있으면 그 연산이나 tensor의 traffic이 시뮬레이션에서 빠지므로, 결과를 내지 않고 멈춥니다.
- weight tensor는 예외입니다. representative pass 하나만 시뮬레이션하므로 weight traffic이 없습니다.

명령이 실패하면 workspace를 지우고 다시 실행합니다.

```bash
./run_manual.sh delete --workspace problematic_exp --confirm
./run_manual.sh all --model bert-block --hardware 36core_12dram --workspace problematic_exp
```

Docker Hub: https://hub.docker.com/r/sdlshinyoungkim/tp_as26
