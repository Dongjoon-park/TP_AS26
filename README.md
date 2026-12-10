# TP_AS26 · 단일 Layer Group의 EDP 최적화

**10차 F는 100회 탐색한 대표 6개 조건에서 이전 main보다 최저 EDP를 평균 10.92% 낮췄습니다.** 6개 조건 모두 개선됐습니다. 직전 개발 버전인 9차 B와 비교하면 평균 개선율은 **1.86%**로, 2개 개선·3개 동률·1개 악화였습니다.

[시뮬레이터 결과 갤러리](results/README.md) · [현재 코드](term_project_dse/sa_operators.py) · [실험 결과 CSV](archive/v10f/pairs.csv) · [OP3 후보 10회·50회 비교](archive/op3-comparison/README.md) · [이전 버전과 Git 이력](archive/README.md) · [실행 환경](#실행-환경)

## 무엇을 최적화하나

한 Layer Group 안에서 연산과 텐서를 어떻게 나누고 어느 코어와 DRAM에 배치할지 결정합니다. 이 분할·배치 정보를 LP-SM이라고 합니다. 목표는 주어진 평가 횟수 안에서 **에너지 × 지연 시간(EDP)** 이 가장 작은 LP-SM을 찾는 것입니다.

프레임워크가 적용 가능한 OP 하나를 무작위로 고르면 정책이 후보를 선택합니다. NetTLM이 완성된 후보를 시뮬레이션하고, SA가 수락 여부를 결정합니다. 정책은 현재 배치의 로그와 탐색 이력을 사용하며 최적 배치를 미리 알 수 없습니다.

| OP | 결정하는 것 | 10차 F의 판단 근거 |
|---|---|---|
| OP0 | 레이어 분할 축과 비율 | 가장 큰 타일의 연산량과 중복 입력 전송 비용을 추정하고 크게 실패한 분할을 피합니다. |
| OP1 | 교환할 코어 쌍 | 관련 통신 경로의 혼잡과 에너지 변화를 계산하고 거절이 반복되면 다른 코어를 탐색합니다. |
| OP2 | 레이어 간 코어 재할당 | 가장 느린 레이어와 전체 부하를 함께 평가합니다. 큰 전송은 분할 구간의 겹침으로 트래픽을 재분배해 비용을 추정합니다. |
| OP3 | 텐서 분할 수·형상·DRAM 순서 | DRAM당 데이터량과 분할 경계를 고려하고 후반부에는 유망한 형상의 통신 비용도 비교합니다. |
| OP4 | 텐서 조각의 목적지 DRAM | 실측 흐름에 대응하는 조각을 찾아 이동 비용을 추정하고 개선 가능성이 높은 후보를 우선합니다. |

## 9차 B에서 바꾼 두 가지

기존 정책은 이동이 한 번 수락되면 이전 배치의 거절 기록을 더 이상 사용하지 않았습니다. 작은 위치 교환 뒤에도 같은 분할을 다시 시도하거나, 거절된 코어 쌍에서 한쪽만 바꿔가며 평가 기회를 소모할 수 있었습니다. 10차 F는 **11번째 평가부터** 두 경우에만 추가 제약을 적용합니다.

1. **OP0에서 큰 손실을 낸 분할을 잠시 기억합니다.** 최근 12회 중 같은 레이어에서 거절되고 `ln(후보 EDP / 현재 EDP) > 0.02`였던 분할을 피합니다. 약 2.02%를 넘는 악화에 해당합니다. OP1·OP4로 위치만 바뀌어도 기록을 활용하고, OP0·OP2·OP3가 수락된 지점에서 과거 기록 조회를 멈춥니다.
2. **OP1에서 다른 코어로 탐색을 넓힙니다.** 현재 배치에서 서로 다른 두 쌍 이상이 거절되면 해당 코어를 모두 제외한 쌍을 먼저 검토합니다. 대안이 없으면 기존 후보를 다시 사용합니다.

OP2~OP4의 선택 로직과 SA의 온도·수락 규칙은 9차 B와 같습니다. [9차 B 원본](archive/v10f/9b.py)과 [10차 F 원본](archive/operators/33f09f74ea/sa_operators.py)을 비교할 수 있습니다.

## 시뮬레이터 원본으로 보는 배치 변화

[전체 결과 모음](results/README.md)에서 대표 LG 6개의 **초기 배치와 100회 중 최저 EDP 배치**를 비교할 수 있습니다. 각 실험에는 코어 매핑, DRAM 배치, 링크 전송량, 경로, 지연 시간, Roofline, SA 수렴 그림과 원본 수치가 있습니다. 아래 그림은 NetTLM 시각화 모듈이 출력한 PNG 원본입니다.

### 1. 같은 수의 코어를 다른 위치에 놓으면 어떻게 달라질까?

**BERT-block 과제 Group A · 시드 106120**에서 네 레이어는 모두 처음과 끝에 각각 9개 코어를 사용했습니다. 분할 형상도 같았지만 코어 순서와 텐서의 DRAM 배치가 바뀌었습니다. `q_proj[1]`은 라우터 28에서 3으로, 입력 `x`는 DRAM 라우터 47에서 24로 옮겨졌습니다. `v_proj_output`은 한 조각에서 네 조각으로 나뉘어 라우터 24, 40, 0, 0에 놓였습니다. 두 조각이 같은 DRAM을 쓰므로 실제 사용한 DRAM은 3개입니다.

| 초기 배치 | 최저 EDP 배치 · 97회차 |
|---|---|
| ![Group A 초기 코어 매핑](results/test0/initial/layer_mapping_partition_LGA.png) | ![Group A 최적 코어 매핑](results/test0/best/layer_mapping_partition_LGA.png) |
| ![Group A 초기 링크별 마지막 전송 시각](results/test0/initial/traffic_heatmap_simulation.png) | ![Group A 최적 링크별 마지막 전송 시각](results/test0/best/traffic_heatmap_simulation.png) |

위쪽 그림에서 `레이어[파티션] → 라우터 ID`를 따라가면 같은 파티션이 어느 물리 위치로 이동했는지 확인할 수 있습니다. 아래 화살표의 색은 각 방향에서 마지막 flit이 전송된 시각입니다. 두 그림의 범례가 다르므로 색의 농도보다 **범례의 시간 값**을 비교하세요.

| Group A 실측 지표 | 초기 | 최저 EDP 배치 | 감소율 |
|---|---:|---:|---:|
| 지연 시간 | 75,637 ns | 35,474 ns | 53.10% |
| 에너지 | 0.457018 mJ | 0.398530 mJ | 12.80% |
| NoC flit-hop | 937,372 | 642,471 | 31.46% |
| NoP flit-hop | 180,584 | 134,609 | 25.46% |
| **EDP** | **34,567.47 mJ·ns** | **14,137.45 mJ·ns** | **59.10%** |

이 실행에서는 에너지보다 지연 시간이 더 크게 줄었습니다. 코어와 DRAM 배치가 함께 바뀌었으므로 감소량 전체를 특정 이동 하나의 효과로 볼 수 없습니다. **59.10%는 같은 실행의 시작점 대비 수치**이며, 9차 B의 최저 EDP와 비교한 개선율은 4.60%입니다. [Group A 경로·타이밍·원본 로그](results/test0/README.md)

### 2. 레이어 사이에 코어를 재분배한 경우

**BERT-block Attention · 시드 106122**에서는 `matmul` 14개는 그대로 두고 `softmax`가 8개에서 7개로, `matmul_1`이 14개에서 15개로 바뀌었습니다. 전체 코어 수는 36개입니다. 아래 매핑과 실행 시간 그림을 함께 보면 연산 배치와 구성 요소별 Load·Compute·Store 시간을 대조할 수 있습니다.

| 초기 배치 | 최저 EDP 배치 · 99회차 |
|---|---|
| ![Attention 초기 매핑](results/test2/initial/layer_mapping_partition_LG1.png) | ![Attention 최적 매핑](results/test2/best/layer_mapping_partition_LG1.png) |
| ![Attention 초기 실행 시간](results/test2/initial/time_breakdown.png) | ![Attention 최적 실행 시간](results/test2/best/time_breakdown.png) |

지연 시간은 44,990 ns에서 27,252 ns로, 에너지는 0.330011 mJ에서 0.255361 mJ로 줄었습니다. EDP는 초기 대비 **53.13%**, 같은 시드의 9차 B 대비 **6.79%** 낮았습니다. [Attention 상세 자료](results/test2/README.md) · [6개 조건의 실측 지표](results/metrics.csv)



## 실험 결과

공식 36코어·12 DRAM 환경에서 각 조건의 초기 LP-SM, 시드, 온도 일정과 평가 횟수를 맞췄습니다. 초기값을 포함한 최저 EDP를 사용합니다. 표의 개선율은 조건마다 `100 × (1 − 10F 최저 EDP / 비교 버전 최저 EDP)`를 계산한 후 동일 가중치로 평균한 값입니다. 양수일수록 10차 F가 유리합니다.

| 비교 기준 | 16개 모델 × 3개 LG · 10회 | 대표 6개 LG · 100회 | 100회 개선 / 동률 / 악화 |
|---|---:|---:|---:|
| [제공된 무작위 정책](archive/operators/5f9e2a1a79/sa_operators.py) | +22.63% | +28.03% | 6 / 0 / 0 |
| [Git 최초 버전](archive/operators/e8afe64324/sa_operators.py) | +5.06% | +7.01% | 5 / 0 / 1 |
| [이전 main](archive/operators/ab7105e97d/sa_operators.py) | +3.00% | +10.92% | 6 / 0 / 0 |
| [9차 B](archive/v10f/9b.py) | 0.00% | +1.86% | 2 / 3 / 1 |

**10회 비교**는 전체 LG에서 초기 탐색 성능을 확인합니다. 첫 10회의 코드 경로가 9차 B와 같음을 확인하고 해당 실측 기록을 재사용했습니다. 이전 main 대비 22개 개선·12개 동률·14개 악화로, BERT-large LG1에서는 20.05% 악화됐습니다.

**100회 비교**는 10차 F의 변경이 작동하는 구간을 포함합니다. 서로 다른 연산 구성 6개에 시드 하나씩을 사용했습니다. 9차 B 대비 개선율 중앙값은 0%입니다. 이 6개 조건은 후보 E와 F의 최종 선택에도 사용해 독립적인 추가 검증이 필요합니다. 모든 하드웨어와 시드에서 개선을 보장하지 않습니다.

### 시뮬레이터에서 확인한 수렴 과정

BERT-block LG1의 `matmul → softmax → matmul_1`을 시드 106122로 실행했습니다. 17회차 OP0에서 처음 다른 분할을 골랐고 두 후보 모두 거절됐습니다. 이후 탐색 경로가 달라져 100회 최저 EDP는 **7,466.01 → 6,959.10 mJ·ns**로 6.79% 낮아졌습니다.

| 9차 B | 10차 F |
|---|---|
| ![9차 B의 NetTLM 수렴 곡선](archive/v10f/figures/9b-convergence.png) | ![10차 F의 NetTLM 수렴 곡선](archive/v10f/figures/10f-convergence.png) |
| [9차 B 반복 기록](archive/v10f/9b-history.csv) | [10차 F 반복 기록](archive/v10f/10f-history.csv) |

그림은 DSE가 생성한 원본입니다. 세로축은 워크스페이스 기본 배치의 EDP(18,847.5)에 대한 최저 EDP 비율입니다. 두 실행의 실제 무작위 시작값은 14,847.19입니다. 그림에 표시된 감소율과 위 표의 버전 간 개선율은 분모가 다릅니다.

<details>
<summary>같은 실행에서 OP별 수락 이동의 평균 개선율 보기</summary>

![10차 F의 OP별 개선율 원본](archive/v10f/figures/10f-operators.png)

한 번의 실행에서 수락된 이동을 집계한 결과입니다. 이전 이동이 다음 배치에 영향을 주므로 OP별 코드 변경의 독립 효과로 해석할 수 없습니다.

</details>

### 전체 모델과 대표 LG 비교

![10차 F의 모델별 평균 및 장기 탐색 결과](archive/v10f/comparison.png)

왼쪽은 모델마다 3개 LG의 평균이고 오른쪽은 100회 실험의 개별 결과입니다. 파란색은 개선, 주황색은 악화를 뜻합니다. 과제 Group A에서는 이전 main보다 36.44% 개선됐지만 Git 최초 버전보다 4.66% 악화됐습니다.

[54개 조건 원본 수치](archive/v10f/pairs.csv) · [반복별 기록](archive/v10f/trace.csv) · [실험 설계와 버전별 이력](archive/README.md) · [4~8차 개발 기록](archive/experiments.md)

---


## 실행 환경

저장소 루트가 컨테이너의 /project입니다. 공식 이미지로 새 컨테이너를 실행한 뒤 호스트에서 작업 파일을 복사합니다.

~~~sh
docker run -dit --name as26-team sdlshinyoungkim/tp_as26@sha256:8dc371b9cfd205a41b0874d339256c725812d4d0ceb277783848e66a4acf8ffc bash
docker cp term_project_dse/sa_operators.py as26-team:/project/term_project_dse/sa_operators.py
docker exec -w /project/term_project_dse as26-team python3 check_fixed_regions.py
docker exec -w /project/term_project_dse as26-team python3 run_dse.py --workspace ../workspaces/manual/TP_AS26 --seeds 0 --iters 100 --save-lp-sm
~~~

위 명령은 공식 초기 배치에서 시작합니다. 12월 3일과 같은 초기 배치에서 현재 정책을 실행하려면 새 컨테이너에서 아래 명령으로 별도 시작 배치를 준비합니다.

~~~sh
docker exec -w /project as26-team cp -r workspaces/manual/TP_AS26 workspaces/manual/replay
docker cp dec03_followup/energy/measured/run_01_seed0/initial_LP-SM.json as26-team:/project/workspaces/manual/replay/stage_4_simulation/LP-SM.json
docker exec -w /project/term_project_dse as26-team python3 run_dse.py --workspace ../workspaces/manual/replay --seeds 0 --iters 18 --save-lp-sm --save-profiles
~~~

새 결과를 공유하려면 docker cp로 결과 폴더를 저장소에 복사한 뒤 커밋하고 push합니다.

---

## NetTLM-DSE Docker 사용 가이드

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
