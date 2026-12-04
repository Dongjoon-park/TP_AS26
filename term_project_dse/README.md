# TP_AS26 텀프로젝트: LP-SM Simulated Annealing DSE

layer group 하나의 LP-SM(어떤 layer/tensor partition을 어느 core/DRAM에 둘지)을 simulated annealing(SA)으로 최적화합니다.
후보 LP-SM은 매번 NetTLM 시뮬레이터(`tlm_sim`)로 평가합니다.

**여러분이 수정하는 것은 `sa_operators.py`의 15개 step 함수 안쪽과, 직접 만든 함수를 넣는 `[helpers]` 영역뿐입니다.**
operator 종류(OP0–OP4), 후보 생성, LP-SM 적용, SA 알고리즘, 평가는 모두 고정입니다.

```
term_project_dse/
├── sa_operators.py          ← 여러분이 편집하는 유일한 파일 (EDIT CODE 영역만)
├── run_dse.py               DSE 실행
├── check_fixed_regions.py   편집 규칙 검사 / 복구
└── framework/               고정 코드: SA, 후보 생성, 유효성 검사, 평가, 그림 (수정 금지)
```

---

## 1. 실행

```bash
cd /project/term_project_dse
python3 run_dse.py --workspace ../workspaces/manual/TP_AS26 --runs 4 --iters 100 --jobs 4
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--workspace` | (필수) | workspace 폴더. layer group이 정확히 1개여야 합니다 |
| `--runs` | 1 | 독립 SA run 개수 |
| `--iters` | 100 | run 하나에서 평가할 후보 LP-SM 수 |
| `--seeds` | 무작위 | run마다 seed 하나씩 (`--seeds 0 12 13 14`). seed는 시작 LP-SM도 정합니다(아래 "시작 LP-SM"). 생략하면 0이 아닌 값을 무작위로 정해 `config.json`에 기록합니다 |
| `--objective` | `edp` | `edp` (latency[ns] × energy[mJ]), `latency`, `energy` |
| `--out` | `term_project_dse/dse_out/<objective>_<시각>` | 결과 폴더 (어디서 실행하든 기본값은 이 위치) |
| `--jobs` | min(runs, CPU/2) | 동시에 돌릴 프로세스 수 |
| `--save-lp-sm` | 끔 | 켜면 run마다 매 iteration의 후보 LP-SM을 `lpsm/iter_<k>.json`으로 저장 (`iter_0000` = 그 run의 시작 LP-SM) |
| `--save-profiles` | 끔 | 켜면 run마다 매 iteration 후보의 tlm_sim 로그를 `profiles/iter_<k>/`에 저장 (`iter_0000` = 시작 LP-SM의 로그). TP_AS26에서 iteration당 약 0.3 MB |

**시작 LP-SM.** run마다 seed로 정해집니다.
- seed 0: workspace LP-SM(`stage_4_simulation/LP-SM.json`)에서 시작합니다.
- 그 밖의 seed: 그 seed로 만든 random LP-SM에서 시작합니다. `run_manual.sh`의 `--init-lp-sm random --seed <S>`와 같은 생성기입니다(roofline으로 core 수를 정하고, partition_dims와 core/DRAM 배치를 무작위로 고름). operator가 바꾸는 부분(compute node, 이동 가능한 DRAM tensor)만 생성기에서 가져오고, weight 항목 등 나머지는 workspace LP-SM 그대로입니다.

같은 seed는 항상 같은 시작 LP-SM을 만듭니다. workspace LP-SM은 seed와 상관없이 모든 run의 비교 기준(`vs_workspace_pct`, `convergence.png`)입니다.

과제 workspace는 `workspaces/manual/TP_AS26/`(Docker: `/project/workspaces/manual/TP_AS26/`)입니다. layer group A 하나(`q_proj`, `k_proj`, `v_proj`, `matmul`)가 `36core_12dram`에 매핑되어 있습니다. workspace LP-SM은 `stage_4_simulation/LP-SM.json`입니다(seed 0의 시작 LP-SM).

```
TP_AS26/
├── config.json                     workspace 정보 (bert-block, 36core_12dram, stage 1–4 완료)
├── hardware.json
├── stage_1_setup/                  bert-block 전체 graph (graph.json, graph.png)
├── stage_2_filter_graph/           filter된 graph (graph.json, graph.png)
├── stage_3_layer_grouping/         config.json, layer_group_A.json   ← DSE 대상 layer group
└── stage_4_simulation/
    ├── LP-SM.json                  workspace LP-SM (seed 0의 시작 LP-SM)
    ├── pass_info.json, stage_result.json   workspace LP-SM의 시뮬레이션 결과 (118516 ns, 0.486958 mJ)
    ├── logs/layer_group_A/         tlm_sim 로그 (flowID, link_load, execution_time, router/port_stats 등)
    └── plots/                      그림 (layer mapping, traffic heatmap, roofline 등. 이름 끝 LGA = layer group A)
```

DSE가 읽는 것은 `hardware.json`, `stage_3_layer_grouping/`, `stage_4_simulation/LP-SM.json`입니다.

workspace LP-SM의 시뮬레이션 결과는 `stage_4_simulation/`에 이미 들어 있습니다. 용량 때문에 flit 단위 원시 기록(`router/flit_trace/`, `d2d_station/`)은 뺐습니다. 필요하면 `/project`에서 `./run_manual.sh simulation --workspace TP_AS26 --overwrite`로 다시 시뮬레이션하면(약 4초) 모두 다시 생깁니다.
`setup`, `filter_graph`, `layer_grouping`, `all`은 TP_AS26에 실행하지 마세요. layer group A와 workspace LP-SM이 다른 것으로 바뀝니다.

TP_AS26 workspace의 시뮬레이션 한 번은 약 3–4초입니다. 실행 순서는 다음과 같습니다.
1. `sa_operators.py`를 검사합니다(5장).
2. workspace LP-SM을 평가합니다.
3. 각 run을 실행합니다. seed가 0이 아닌 run은 먼저 random 시작 LP-SM을 만들어 평가합니다.

### 출력 (`--out`)

DSE는 입력 workspace를 바꾸지 않습니다. 결과는 모두 `--out` 폴더에 생깁니다. Docker에서는 기본값이 `/project/term_project_dse/dse_out/`입니다.

```
config.json              입력 옵션, seed, run별 시작(start: workspace/random), workspace LP-SM 결과
initial/                 workspace LP-SM 결과(result.json)와 로그(logs/)
run_01_seed<S>/
    initial_LP-SM.json   이 run의 시작 LP-SM (seed 0이면 workspace LP-SM)
    initial_result.json  그 결과
    initial_logs/        그 LP-SM의 tlm_sim 로그
    history.csv          iteration마다 한 줄 (적용 가능 operator, 선택된 operator, 선택값, latency, energy,
                         Δ, 수락 여부, energy 성분 ...)
    best_LP-SM.json      이 run의 최고 LP-SM
    best_result.json     그 결과
    best_logs/           그 LP-SM의 tlm_sim 로그
    lpsm/                --save-lp-sm일 때만: iter_0000.json(시작 LP-SM), iter_0001.json ... (iteration k의 후보 LP-SM)
    profiles/            --save-profiles일 때만: iter_0000/, iter_0001/ ... (그 LP-SM의 tlm_sim 로그, best_logs/와 같은 파일들)
summary.csv              run별 요약 (improvement_pct: 시작 LP-SM 대비, vs_workspace_pct: workspace LP-SM 대비 개선율 %)
best_LP-SM.json          전체 run 중 최고 LP-SM
figures/                 아래 그림 4장 (PNG)
```

run 중에는 `run_XX_seed<S>/work/`에서 후보를 시뮬레이션하고, run이 끝나면 지웁니다. 남는 것은 시작 LP-SM, 최고 LP-SM과 그 로그입니다.
`lpsm/`의 파일은 `best_LP-SM.json`과 같은 형식입니다. iteration k에서 수락된 LP-SM(현재 LP-SM)은 k 이하에서 `history.csv`의 `accepted`가 `True`인 마지막 iteration의 파일입니다(없으면 `iter_0000`).

**LP-SM 하나를 manual 흐름으로 다시 시뮬레이션하기.** `lpsm/iter_<k>.json`, `initial_LP-SM.json`, `best_LP-SM.json`은 모두 workspace의 `stage_4_simulation/LP-SM.json`에 그대로 넣어 시뮬레이션할 수 있고, 결과(latency, energy)는 DSE 기록과 같습니다. TP_AS26의 `LP-SM.json`을 바꾸면 seed 0의 시작 LP-SM도 바뀌므로, workspace를 복사해서 씁니다(`/project`에서).

```bash
cp -r workspaces/manual/TP_AS26 workspaces/manual/my_check
cp term_project_dse/dse_out/<out>/run_02_seed5/lpsm/iter_0003.json workspaces/manual/my_check/stage_4_simulation/LP-SM.json
./run_manual.sh simulation --workspace my_check --overwrite
```

결과는 `my_check/stage_4_simulation/`에 생깁니다: `stage_result.json`(latency, energy), `logs/layer_group_A/`(tlm_sim 로그 전체), `plots/`(layer mapping, traffic heatmap 등).

| 그림 | 내용 |
|---|---|
| `convergence.png` | 지금까지의 최고값(workspace LP-SM 대비 비율, iteration 0은 각 run의 시작 LP-SM): run 평균, run 간 최소–최대 범위, 최고 run |
| `operator_selection.png` | operator별 선택 비율과, 그 iteration에 적용 가능한 operator 중 균등 선택일 때의 기대 비율 |
| `operator_acceptance.png` | operator별 수락(Δ ≤ 0) / 수락(Δ > 0, uphill) / 거절 비율 |
| `operator_improvement.png` | operator별로 수락된 이동 하나의 평균 개선율 (1 − f_new/f_current)×100: (a) 수락된 이동 전체, (b) 그중 Δ < 0인 것 |

그림은 DSE가 끝날 때 자동으로 그립니다. 다시 그리려면 `python3 -m framework.figures <out 폴더>`를 실행합니다(`term_project_dse/`에서).

종료 코드는 다음과 같습니다.

| 코드 | 의미 |
|---|---|
| 0 | 정상 종료 |
| 1 | 입력 또는 workspace 오류 |
| 2 | step 함수 오류, 또는 유효하지 않은 LP-SM |
| 3 | `sa_operators.py` 검사 실패 |
| 4 | 시뮬레이터 실패 |

---

## 2. SA 알고리즘 (고정)

iteration k = 1 … N마다 다음을 합니다.

1. **operator 선택:** 적용 가능한 operator 중 하나를 균등 확률로 고릅니다.
2. **step 호출:** 그 operator의 step 함수들을 차례로 불러 후보 LP-SM을 만듭니다(3장).
3. **평가:** 유효성 검사(7장)를 한 뒤 시뮬레이션합니다.
4. **수락 판단:** Δ = ln(f(후보) / f(현재))로 계산합니다.
   - Δ ≤ 0이면 항상 수락합니다.
   - Δ > 0이면 일정 확률로 수락합니다. 이 확률은 나빠진 정도가 클수록, iteration이 진행될수록 작아집니다.
   - 나빠진 후보를 수락해도 지금까지의 최고 LP-SM은 따로 저장됩니다.

**난수.** run seed에서 서로 독립인 난수열 3개를 만듭니다.
- operator 선택용
- 수락 판단용
- step 함수에 넘기는 `rng`: iteration마다 (run seed, iteration)으로 새로 만듭니다. 한 iteration 안의 step들은 같은 `rng`를 씁니다.

seed는 시작 LP-SM도 정합니다(1장). 그래서 같은 seed라면 step 함수를 어떻게 바꿔도 **시작 LP-SM과 operator 순서는 같습니다**. 같은 seed로 baseline과 여러분의 코드를 1:1로 비교할 수 있습니다. 같은 seed와 같은 코드로 다시 돌리면 결과가 그대로 재현됩니다.

---

## 3. Operator와 step

각 step 함수는 `(ctx, 앞 step의 선택값..., candidates, rng)`를 받아 `candidates` 중 하나를 반환합니다.

- `candidates`는 비어 있지 않은 tuple입니다.
- 끝까지 유효한 LP-SM이 되는 선택지만 들어 있습니다.
- 어떤 값을 골라도 LP-SM은 실제로 바뀝니다.

반환값이 `candidates`에 없으면(타입까지 비교) 오류로 종료합니다. list는 tuple로 바꿔 비교하므로 `[1, 3, 3]`이나 `([1, 2], [3, 3])`처럼 돌려줘도 됩니다. 반환값으로 LP-SM을 바꾸는 코드는 고정입니다.

| step | 함수 | 앞 step 값 | candidates | 의미 |
|---|---|---|---|---|
| **OP0** | *Layer repartitioning* | | | core는 그대로, 분할 모양만 변경 |
| 0-1 | `op0_select_layer` | – | layer 이름 | 바꿀 layer |
| 0-2 | `op0_select_dims` | layer | dims tuple | 새 partition_dims (같은 core 수, 현재와 다름) |
| **OP1** | *Core swap* | | | 두 partition의 core 맞교환 |
| 1-1 | `op1_select_cores` | – | core router id 쌍 `(a, b)`, a < b | 맞바꿀 두 core (모든 core 쌍. 같은 layer 가능: 그 layer의 partition 순서가 바뀜) |
| **OP2** | *Core transfer* | | | core 하나를 layer A → B로 이동 |
| 2-1 | `op2_select_donor_receiver` | – | layer 이름 쌍 `(A, B)` | 내주는 layer A와 받는 layer B (순서가 방향: `(B, A)`는 B → A 이동) |
| 2-2 | `op2_select_core_to_move` | A, B | A의 core router id | 옮길 core (A에서 그 뒤의 partition은 한 칸씩 앞으로) |
| 2-3 | `op2_select_dims` | A, B, core | dims tuple 쌍 `(A dims, B dims)` | A의 새 dims (core −1)와 B의 새 dims (core +1). 두 목록의 모든 조합 |
| 2-4 | `op2_select_insert_position` | A, B, core, B dims | B의 index | B의 router_ids에서 core를 넣을 위치 (= core가 맡을 B의 partition 번호) |
| **OP3** | *Tensor repartitioning* | | | DRAM tensor partition 수/모양 변경 |
| 3-1 | `op3_select_tensor` | – | tensor 이름 | 바꿀 tensor (weight 제외) |
| 3-2 | `op3_select_action` | tensor | `"inc"`/`"dec"`/`"keep"` | partition +1 / −1 / 수 유지 |
| 3-3 | `op3_select_dims` | tensor, action | dims tuple | 새 partition_dims |
| 3-4 | `op3_select_dram_or_partition` | tensor, action, dims | inc: DRAM id, dec: index | 추가할 DRAM(쓰지 않는 DRAM) / 뺄 partition |
| 3-5 | `op3_select_insert_position` | tensor, dram | index | inc일 때 새 DRAM을 넣을 위치 |
| **OP4** | *Tensor partition relocation* | | | partition 하나를 다른 DRAM으로 이동 |
| 4-1 | `op4_select_tensor` | – | tensor 이름 | 옮길 tensor (weight 제외) |
| 4-2 | `op4_select_partition` | tensor | index | 옮길 partition |
| 4-3 | `op4_select_dram` | tensor, partition | DRAM id | 목적지 (현재 DRAM 제외. 같은 tensor의 다른 partition이 있는 DRAM도 가능하며, 그러면 두 partition이 한 DRAM에 같이 놓임) |

partition `i`는 `router_ids[i]`에 놓입니다. partition 번호는 row-major이고, partition_dims의 마지막 차원이 가장 빨리 변합니다.
그래서 같은 core 집합이라도 순서(index)가 바뀌면 배치가 달라집니다.

---

## 4. 예시

```python
def op0_select_layer(ctx, candidates, rng):
    """[0-1] ..."""
    # EDIT CODE BELOW [0-1]
    # compute가 가장 늦게 끝나는 layer를 고른다 (execution_time.csv)
    done = {row["router_id"]: row["compute_complete_ns"]
            for row in ctx.logs["execution_time.csv"]
            if row["component_type"] == "core" and row["compute_complete_ns"] is not None}
    def finish(layer):
        return max(done.get(r, 0) for r in ctx.lpsm["compute_nodes"][layer]["router_ids"])
    return max(candidates, key=finish)
    # EDIT CODE ABOVE [0-1]
```

`[helpers]`에 함수를 만들어 두고 여러 step에서 부를 수도 있습니다.

```python
# EDIT CODE BELOW [helpers]
def consumer_cores(ctx, tensor):
    """tensor를 읽는 layer들의 core 목록"""
    return [r for c in ctx.tensors[tensor]["consumers"] if c in ctx.lpsm["compute_nodes"]
            for r in ctx.lpsm["compute_nodes"][c]["router_ids"]]
# EDIT CODE ABOVE [helpers]
```

```python
def op4_select_dram(ctx, tensor, partition, candidates, rng):
    """[4-3] ..."""
    # EDIT CODE BELOW [4-3]
    # 이 tensor를 쓰는 core들에 hop 수가 가장 가까운 DRAM (chiplet 경계는 4배 가중)
    cores = consumer_cores(ctx, tensor)
    if not cores:
        return rng.choice(candidates)
    return min(candidates, key=lambda d: sum(ctx.hops(d, r) + 4 * ctx.d2d_hops(d, r) for r in cores))
    # EDIT CODE ABOVE [4-3]
```

---

## 5. 편집 규칙

- **고칠 수 있는 범위:** `# EDIT CODE BELOW [...]`와 `# EDIT CODE ABOVE [...]` 사이만 고칠 수 있습니다. 줄 수는 자유입니다.
  - `[0-1]` … `[4-3]`: 각 step 함수의 본문
  - `[helpers]`: 파일 앞쪽에 있는 영역으로, 여러 step 함수에서 함께 쓸 함수를 만들어 넣습니다.
- **`[helpers]` 규칙:**
  - `def` 문만 넣을 수 있습니다. 모듈 수준 변수, class, import는 넣을 수 없습니다.
  - decorator는 쓸 수 없고, 인자의 기본값은 상수(숫자, 문자열, `None`, 그 tuple)만 됩니다.
  - step 함수 이름과 파일 머리에서 import한 이름(`math`, `Counter`, `defaultdict`, `fmean`, `mean`, `median`, `pstdev`, `quantiles`, `stdev`)은 함수 이름으로 쓸 수 없습니다.
  - 함수 본문에는 아래 금지 사항이 똑같이 적용됩니다.
- **고정 범위:** marker 줄, 함수 정의 줄, docstring, 파일 머리의 import는 고정입니다.
- **사용 가능한 모듈:** `math`, `Counter`, `defaultdict`, 그리고 `statistics`의 `fmean`, `mean`, `median`, `pstdev`, `quantiles`, `stdev`.
- **금지 사항** (편집 영역 안):
  - `import`, `global`, `nonlocal`
  - `open`, `exec`, `eval`, `compile`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `input`, `super` ...
  - `__`로 시작하는 이름, `_`·`f_`·`gi_`·`cr_`·`ag_`·`tb_`·`co_`로 시작하는 속성 (예: `ctx.__class__`, `g.gi_frame`)
  - 속성에 대입하기 (`x.a = 1`, `del x.a`). `ctx`, `rng`를 포함해 어떤 객체든 마찬가지입니다.
  - 인자(`ctx`, `candidates`, 앞 step 값, `rng`)나 지역 변수가 아닌 객체에 item을 대입하기 (`ctx.hw["x"] = 1`)
  - 함수 밖으로 들여쓰기를 빼서 모듈 수준 코드를 쓰기
- **실행 중 차단:** step 함수가 실행되는 동안에는 프로세스 실행(시뮬레이터 포함), 파일 열기, 코드 불러오기가 막혀 있습니다. 시도하면 예외를 잡더라도 그 run은 step 오류(코드 2)로 끝납니다. 후보의 평가는 framework만 합니다.
- **허용:** 함수 안에서 helper 함수를 정의하거나 지역 변수(dict, list 등)를 만들고 고치는 것은 괜찮습니다.
- **step 사이, iteration 사이 상태:** 넘길 수 없습니다. `ctx`와 `rng`는 읽기 전용이고, 모듈 수준 객체와 함수 속성에도 저장할 수 없습니다. 여러 선택을 함께 정해야 하면 각 step에서 같은 계산을 다시 하세요. 지난 iteration의 정보는 `ctx.history`와 `ctx.last_candidate`에 있습니다.
- **난수:** 넘겨받은 `rng`만 쓰세요. 쓸 수 있는 함수는 `random`, `uniform`, `randint`, `randrange`, `choice`, `choices`, `sample`, `shuffle`, `gauss`, `normalvariate`, `expovariate`, `triangular`, `betavariate`, `lognormvariate`입니다(`seed`, `getstate`, `setstate`는 없음).

```bash
python3 check_fixed_regions.py            # 검사 (run_dse.py도 시작할 때 같은 검사를 합니다)
python3 check_fixed_regions.py --repair   # 편집 영역 밖을 원래대로 복구 (편집 영역 코드는 유지, 이전 파일은 .bak)
```

자동 포매터(black 등)가 docstring이나 marker를 바꾸면 검사에 실패합니다. 이때는 `--repair`로 복구하세요.
`framework/`와 `run_dse.py`도 원본인지 검사합니다.
**채점은 제출한 `sa_operators.py`만 받아 공식 환경에서 다시 실행한 결과로 합니다.**

---

## 6. `ctx`

`ctx`는 매 iteration마다 새로 만든 **읽기 전용** 복사본입니다. 표에서 "현재 LP-SM"은 마지막으로 수락된 LP-SM입니다.

- 필드를 바꾸거나 새로 추가할 수 없습니다 (`ctx.plan = ...` → 오류).
- 안의 dict는 읽기 전용 mapping이고(`[]`, `.get`, `.items()` 등 읽기는 그대로), list는 tuple입니다.
- 고쳐 가며 쓰고 싶으면 `ctx.mutable(x)`로 보통 dict/list 복사본을 만듭니다. 예: `lp = ctx.mutable(ctx.lpsm)`.

| 필드 | 내용 |
|---|---|
| `ctx.iteration`, `ctx.n_iters` | 현재 iteration (1부터), 전체 iteration 수 |
| `ctx.temperature`, `ctx.objective` | 이번 온도, `"edp"` / `"latency"` / `"energy"` |
| `ctx.lpsm` | 현재 LP-SM: `{"compute_nodes": {layer: {"router_ids", "partition_dims"}}, "tensor_nodes": {...}}` |
| `ctx.layers[layer]` | `einsum`, `output_labels`, `output_shape`, `macs`(전체 MAC), `contraction_size`, `inputs`(tensor·source·shape·is_weight), `consumers`, `dim_limits`(차원별 최대 분할), `constraints` |
| `ctx.tensors[tensor]` | DRAM tensor(weight 제외): `shape`, `bytes`, `labels`, `producers`, `consumers`, `dim_limits` |
| `ctx.hw` | `grid_x`, `grid_y`, `cores`, `drams`, `mac_units_per_core`, `timing`, `network`, `xy[r]`, `chiplet[r]` |
| `ctx.xy(r)`, `ctx.chiplet(r)` | router의 (x, y) = (열, 행), chiplet 번호 |
| `ctx.hops(a, b)`, `ctx.d2d_hops(a, b)` | X-Y 경로의 hop 수, 그중 chiplet 경계(NoP) 통과 수 |
| `ctx.core_owner(r)` | core `r`에 놓인 partition의 (layer, index). 비어 있으면 `None` |
| `ctx.current` | 현재 LP-SM 결과: `latency_ns`, `energy_mj`, `edp`, `objective`, `energy_breakdown` |
| `ctx.logs` | 현재 LP-SM의 tlm_sim 로그 (아래) |
| `ctx.last_candidate` | 직전 iteration 후보(수락 여부 무관): `operator`, `choices`, `lpsm`, `result`, `logs`, `objective`, `delta`, `accepted`. 첫 iteration에서는 `None` |
| `ctx.history` | 끝난 iteration마다 dict 하나 (history.csv와 같은 열) |
| `ctx.best`, `ctx.initial` | 지금까지 최고 결과, 이 run의 시작 LP-SM 결과 |

`ctx.logs`의 키는 로그 파일 이름이고, 값은 행 목록(행마다 읽기 전용 dict, 목록은 tuple)입니다. 숫자는 int/float로 바꾸고 `NA`는 `None`으로 바꿉니다.

| 키 | 내용 |
|---|---|
| `execution_time.csv` | router별 load / compute / store 완료 시각 (ns) |
| `allocation.csv` | router별 담당 node, MAC 수, load/store byte, flow ID |
| `flowID.csv` | flow별 src, dst, tensor, byte, tile 범위, 첫 injection / 마지막 ejection 시각 |
| `link_load.csv` | link별 traffic byte, 대역폭, 실효 대역폭, 지나간 flow, 마지막 flit 시각 |
| `dram_access.csv` | DRAM별 read / write 수, 실효 대역폭 |
| `sa_fail.csv`, `sa_fail_by_port.csv` | flow별 / port별 switch allocation 실패(경합) 수와 막은 flow |
| `router/port_stats/router_<N>_port_stats.csv` | router port별 1000 ns 구간의 flow별 flit 수 |

`best_logs/`, `initial_logs/`(run의 시작 LP-SM), `initial/logs/`(workspace LP-SM)에서 같은 파일을 직접 열어 볼 수 있습니다.

---

## 7. LP-SM 유효성 검사 (매 후보)

| 규칙 | 내용 |
|---|---|
| R1 | 구조가 workspace LP-SM과 같음 (node 목록, weight 항목, 기타 키) |
| R2 | compute node는 core에만, tensor node는 DRAM에만 놓임 |
| R3 | `len(router_ids) == prod(partition_dims) ≥ 1` |
| R4 | partition_dims의 rank가 출력과 같고, 차원별 최대 분할(`no_split` → 1, `aligned:k` → size/k)을 지킴 |
| R5 | 모든 core에 layer partition이 정확히 하나 (빈 core도, 두 partition이 놓인 core도 안 됨). 시작 LP-SM(workspace, random 모두)도 이 조건을 지키며, OP0–OP4는 이 조건을 유지합니다 |
| R6 | 모든 router가 자기 tile에 필요한 byte 이상을 받고, core마다 MAC 수가 tile 이론값과 같음 (pass_info 대 einsum 계산). 필요 이상으로 받는 양은 오류가 아니라 history의 `overfetch`에만 기록 |
| R7 | router id와 dims가 정수 |

후보는 고정 코드가 만들기 때문에 정상이라면 위반이 생기지 않습니다. 위반이 생기면 다음과 같이 처리하고 실행을 멈춥니다.
- 위반 내용, operator, 선택값을 출력합니다.
- 후보를 `run_XX/invalid_LP-SM.json`으로 저장합니다.
- 종료 코드 2로 끝냅니다.

---

## 8. Energy 모델

`run_manual`의 Total energy와 같은 값입니다. 단위 이벤트당 단가는 다음과 같습니다. flit = 32 B이고 INT8 기준입니다.

| 항목 | 세는 것 | 단가 |
|---|---|---|
| MAC | core가 실행한 MAC 수 | 0.018 pJ |
| SRAM (계산) | 계산 중 SRAM read / write 수 (아래) | 10.088 / 9.852 pJ per 32 B |
| SRAM (전송) | core가 보낸 / 받은 data flit 수 | 10.088 / 9.852 pJ per flit |
| DRAM | DRAM read / write data flit 수 | 2688 pJ per flit (10.5 pJ/bit) |
| NoC | chip 안 link를 지난 flit-hop 수 (head flit 포함) | 102.4 pJ (0.4 pJ/bit) |
| NoP | chiplet 경계 link를 지난 flit-hop 수 | 614.4 pJ (2.4 pJ/bit) |

**계산 SRAM.** core는 32 lane × 32 vector(1024 MAC) 배열이고, weight-stationary로 동작한다고 봅니다. 출력 tile을 rows = prod(출력[:-1]), cols = ⌈출력[-1] / 32⌉, kc = ⌈K / 32⌉(K = contraction 크기)로 놓으면 다음과 같습니다.
- **contraction 연산** (예: `bsi,io->bso`, `bhsd,bhde->bhse`)
  - 첫 operand read: rows · cols · kc
  - 둘째 operand read: (둘째 operand 중 출력에 있는 차원의 tile 크기 곱) · kc. K 방향 32개 묶음을 한 번씩 읽습니다.
  - partial sum read: rows · cols · kc, write: rows · cols · kc
- **element-wise 연산** (예: `bse,bse->bse`, softmax): operand마다 rows · cols read, 출력 rows · cols write

**포함하지 않는 것:**
- weight 전송: weight는 SRAM에 상주한다고 가정해 NoC/DRAM traffic이 없습니다.
- static / leakage energy

`history.csv`에는 성분별 값(`sram_compute_pj`, `sram_transfer_pj`, `dram_pj`, `noc_pj`, `nop_pj`, `mac_pj`)이 기록됩니다.
성분마다 LP-SM에 따라 변하는 정도가 다릅니다.
- **MAC:** LP-SM과 무관한 상수입니다.
- **DRAM:** 읽고 쓰는 활성값의 양이 고정이라 거의 일정합니다. multicast는 DRAM에서 한 번만 읽습니다.
- **계산 SRAM:** 조금 변합니다(시험한 workspace에서 10–14%). 둘째 operand(weight 등)를 여러 core가 각자 읽는 양과 32 단위 올림에 따라 달라집니다.
- **NoC/NoP 전송:** 매핑에 따라 가장 크게 바뀝니다. hop 수, chiplet 경계 통과, 데이터 중복 전송이 영향을 줍니다.
