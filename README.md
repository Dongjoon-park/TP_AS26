# pdj · 4차 LP-SM 탐색 개선

같은 배치에서 이미 거절된 후보를 다시 평가하는 횟수를 줄여, 제한된 탐색 횟수 안에 더 낮은 EDP를 찾도록 [sa_operators.py](term_project_dse/sa_operators.py)를 수정했습니다.

- **OP0~OP2**에서 아직 시도하지 않은 레이어 분할, 코어 교환, 코어 이동을 우선합니다.
- **OP3**에서 같은 텐서와 분할에 대해 다른 DRAM이나 삭제 위치를 먼저 시도합니다.
- **OP4**에서는 거절 당시 채택 확률이 5% 이하였던 이동만 뒤로 미룹니다. 새 배치가 채택되면 이전 거절 이력은 초기화합니다.

같은 초기 배치와 평가 횟수로 비교한 12개 조건에서 4차의 최저 EDP는 main(`e7a32b03`)보다 평균 **3.31% 낮았습니다**(6승 6무). 별도 시드 6개에서는 2차와 4차가 모두 동률이었습니다.

---

# TP_AS26 · NetTLMSim 공동 실험

두 사람이 번갈아 수정할 파일은 [term_project_dse/sa_operators.py](term_project_dse/sa_operators.py)입니다. 12월 3일 최고 기록의 정책을 적용했습니다. 먼저 git pull --ff-only로 동기화한 뒤 EDIT CODE 영역을 수정하고, 해당 파일만 커밋해 push합니다.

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
