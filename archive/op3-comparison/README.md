# OP3 후보 비교와 최종 제출 코드

50회 평가 예산에서 **Git v10F를 최종 제출 코드로 선택했습니다.** 1번은 32개 조건의 1,600개 회차에서 v10F와 같은 누적 최저 EDP를 기록했습니다. 2번은 독립된 10회 실험에서 평균 최저 EDP를 0.2667% 낮췄고, 50회 실험에서는 0.6970% 높였습니다. [제출 코드](../../term_project_dse/sa_operators.py)

## 실험 범위

NetTLM 1.0.0과 공식 36코어·12 DRAM을 사용했습니다. 16개 모델에서 첫 그룹과 추가 그룹을 한 개씩 뽑아 32개 조건을 평가했습니다. 각 실행은 단일 Layer Group을 최적화합니다. 같은 조건의 각 후보는 동일한 시작 LP-SM과 SA 시드를 사용합니다. 이전 그룹의 DRAM을 참조하는 입력은 준비 단계에서 해당 고정 배치를 보존했습니다.

추가 그룹의 시작 EDP는 과거 7·8차 Git 표의 값과 달랐습니다. Qwen3-0.6B 추가 그룹은 Git에 기록된 코어 이동 방향으로 유효한 시작 배치를 재구성했습니다. 아래 수치는 이 아카이브에 저장한 시작 입력으로 실행한 버전 간 비교입니다. [실제 입력 및 회차별 로그](matched-inputs-and-histories.zip)

## 비교 결과

최저 EDP에는 초기 배치를 포함합니다. 각 조건에서 `100 × (1 − 후보 EDP / v10F EDP)`를 계산한 뒤 같은 가중치로 평균했습니다. 양수는 후보의 EDP가 더 낮았음을 뜻합니다. 초반 지표는 각 회차까지의 최저 EDP를 1~10회에 걸쳐 평균한 값으로 비교했습니다.

| 후보 | 예산 | 조건 | 최저 EDP 개선율 | 1~10회 누적 최저 EDP 개선율 | 개선 / 동률 / 악화 |
|---|---:|---:|---:|---:|---:|
| OP0·OP2 타일 기반 후보 | 10 | 32 | −1.2931% | +0.2048% | 8 / 9 / 15 |
| OP3 1번 | 10 | 4 | 0.0000% | 0.0000% | 0 / 4 / 0 |
| OP3 2번 | 10 | 4 | +0.0133% | +0.0135% | 2 / 2 / 0 |
| OP3 2번 | 10 | 32 | +0.2667% | +0.1289% | 7 / 24 / 1 |
| OP3 1번 | 50 | 32 | 0.0000% | 0.0000% | 0 / 32 / 0 |
| OP3 2번 | 50 | 32 | −0.6970% | +0.0034% | 7 / 13 / 12 |

별도로 실행한 공식 BERT Group A, 시드 0, 20회에서는 v10F와 1번이 모두 19회차에 최저 EDP 19,653.3986 ns·mJ를 기록했습니다. 지연은 52,300 ns, 에너지는 0.375782 mJ였습니다. 10회와 50회 실행은 각 예산에 맞춰 SA 온도 일정을 따로 적용했습니다. 이 비교의 결론은 평가 횟수 기준이며, 동일 조건의 실제 소요 시간 순위나 세 후보의 100회 종합 순위는 측정 범위에 포함되지 않습니다.

## 후보별 변경

- **OP0·OP2 타일 기반 후보**는 출력 텐서 조각과 multicast 경로를 이용해 분할 후보의 순위를 조정하고, 텐서 타일이 겹치는 범위를 이용해 이전한 코어를 어느 위치에 넣을지 평가했습니다. [후보 코드](policies/tile-aware.py) · [32개 조건 결과](tile-aware-all-10.csv)
- **OP3 1번**은 마지막 삽입 위치 선택에서 앞 단계가 고른 분할을 재구성해 실제 선택한 DRAM을 기준으로 위치를 평가합니다. OP3 비용 함수에는 latency와 energy 전용 분기도 추가했습니다. [후보 코드](policies/op3-1st.py) · [4개 조건 결과](op3-screen-10.csv)
- **OP3 2번**은 OP3의 분할 개수, 모양, DRAM 배치에 같은 통신 비용 평가를 사용합니다. 10회에서는 BERT-small의 추가 그룹에서 7.41% 개선됐고, 50회에서는 Qwen2-0.5B 추가 그룹에서 19.63% 개선됐습니다. 50회 BERT-base 첫 그룹에서는 18.84% 악화됐습니다. [후보 코드](policies/op3-2nd.py) · [전체 10회 결과](op3-all-10.csv) · [전체 50회 결과](op3-all-50.csv)

## 수렴

위 패널은 각 시작 배치의 EDP를 100%로 놓고 구한 32개 평균입니다. 아래 패널은 같은 회차에서 v10F와 각 후보의 EDP 차이를 조건별로 계산한 평균입니다. 0보다 높을수록 후보의 EDP가 높습니다. v10F와 1번의 곡선은 모든 회차에서 겹칩니다.

![50회 평가에서 Git v10F와 OP3 두 후보의 수렴 및 기준 대비 차이](convergence_three_policies.png)

## 재현 방법

아래 명령은 공식 Docker 이미지의 `/project` 안에서 실행합니다. 저장소의 `archive` 디렉터리를 컨테이너의 `/project/archive`에 복사합니다. 예시는 BERT-small 추가 그룹, 시드 620666, 50회입니다. 모델과 조건은 압축 파일의 `official-16.csv`와 각 결과 CSV에서 확인할 수 있습니다.

```bash
cd /project
bundle=/project/archive/op3-comparison
scratch=$(mktemp -d /project/op3_replay.XXXXXX)
python3 -m zipfile -e "$bundle/matched-inputs-and-histories.zip" "$scratch"

mkdir "$scratch/policy"
cp /project/term_project_dse/run_dse.py "$scratch/policy/"
ln -s /project/term_project_dse/framework "$scratch/policy/framework"
cp "$bundle/policies/op3-2nd.py" "$scratch/policy/sa_operators.py"

PYTHONPATH=/project python3 "$scratch/policy/run_dse.py" \
  --workspace "$scratch/inputs/bert-small/random" \
  --runs 1 --seeds 620666 --iters 50 --objective edp \
  --out "$scratch/result"
```

v10F를 재현할 때는 `policies/op3-2nd.py` 대신 `/project/archive/operators/33f09f74ea/sa_operators.py`를 복사합니다. 1번은 `policies/op3-1st.py`를 사용합니다. 비교 시에는 새 결과 디렉터리를 지정하고 `initial_LP-SM.json`과 `history.csv`를 대조합니다.

공식 이미지와 NetTLM 버전은 저장소의 실행 환경 안내와 압축 파일의 `VERSION`을 참고합니다. zip에는 32개 입력과 10회·50회 실행의 로그, 시작 배치, 지표가 포함되어 있습니다. 공식 BERT Group A의 20회 비교 로그는 `runs/20/official-bert/seed0`에서 확인할 수 있습니다. [공식 실행 환경](../../README.md#실행-환경) · [기존 4·7·8차 실험과 Git 이력](../README.md) · [기존 v10F 100회 실험의 시뮬레이터 결과](../../results/README.md)
