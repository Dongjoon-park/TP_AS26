# 10차 F 시뮬레이션 결과

[프로젝트 설명](../README.md) · [6개 조건의 배치별 실측값](metrics.csv) · [54개 조건의 버전 비교](../archive/v10f/pairs.csv) · [반복별 수렴 기록](../archive/v10f/trace.csv) · [원본 이미지 해시](images.csv)

## 실험별 바로가기

표에서 실험명을 선택하면 초기와 최저 EDP 배치의 그림이 나란히 열립니다. **매핑**은 NetTLM의 `layer_mapping_partition_*.png` 원본입니다. 아래 감소율은 각 시드의 초기 EDP를 기준으로 합니다. 단위는 mJ·ns입니다.

| 실험 | 시드 | 초기 EDP | 최저 EDP | 감소율 | 매핑 |
|---|---:|---:|---:|---:|---|
| [BERT-block · 과제 Group A](test0/README.md) | 106120 | 34,567.47 | 14,137.45 | 59.10% | [초기](test0/initial/layer_mapping_partition_LGA.png) · [최적](test0/best/layer_mapping_partition_LGA.png) |
| [BERT-small · QKV](test1/README.md) | 106121 | 801.56 | 463.06 | 42.23% | [초기](test1/initial/layer_mapping_partition_LG0.png) · [최적](test1/best/layer_mapping_partition_LG0.png) |
| [BERT-block · Attention](test2/README.md) | 106122 | 14,847.19 | 6,959.10 | 53.13% | [초기](test2/initial/layer_mapping_partition_LG1.png) · [최적](test2/best/layer_mapping_partition_LG1.png) |
| [ViT-small · FFN](test3/README.md) | 106123 | 1,117.55 | 501.89 | 55.09% | [초기](test3/initial/layer_mapping_partition_LG2.png) · [최적](test3/best/layer_mapping_partition_LG2.png) |
| [Qwen2-0.5B · 출력 투영](test4/README.md) | 106124 | 97,565.67 | 43,944.11 | 54.96% | [초기](test4/initial/layer_mapping_partition_LG1.png) · [최적](test4/best/layer_mapping_partition_LG1.png) |
| [Qwen2-0.5B · Gated FFN](test5/README.md) | 106125 | 160,262.84 | 123,037.90 | 23.23% | [초기](test5/initial/layer_mapping_partition_LG2.png) · [최적](test5/best/layer_mapping_partition_LG2.png) |

## 그림 읽는 순서

1. **매핑과 분할** · 레이어 색상, 파티션 인덱스, 라우터 번호를 따라갑니다. `LP-SM.json`에서 `router_ids`의 순서와 `partition_dims`를 함께 비교합니다. Group A는 레이어별 코어 수가 같아도 배치가 달라지고, Attention은 레이어별 코어 수까지 달라집니다.
2. **전송 경로** · 아래 그림은 Group A에서 각 배치의 목적지가 가장 많은 흐름을 하나씩 골라 그린 결과입니다. 녹색은 송신지, 빨간색은 수신지, 파란 화살표는 경로, 오른쪽은 해당 텐서의 전송 영역입니다. 초기에는 라우터 13, 최저 EDP 배치에서는 라우터 3에서 출발합니다. 서로 다른 타일을 전송하므로 경로 길이만으로 전체 성능을 판단하지 않습니다.
3. **혼잡과 지연** · 링크 전송량, 마지막 전송 시각, 흐름별 평균 지연을 대조합니다. 마지막 전송 시각이 늦은 링크가 항상 가장 많은 데이터를 옮긴 링크는 아닙니다. `traffic_heatmap_link_flows.csv`의 flow ID를 `flowID.csv`에서 찾으면 그 경로의 텐서와 송수신지를 확인할 수 있습니다.
4. **실행과 탐색** · 시간 분해와 Roofline은 하나의 배치를 설명합니다. `search/`의 수렴·OP 선택·수락·개선 그림은 100회 전체 탐색을 설명합니다. 최저 EDP를 처음 기록한 반복과 해당 OP는 `history.csv`의 `best_objective`와 `operator`에서 확인합니다.

| Group A 초기 · flow 99 | Group A 최저 EDP · flow 18 |
|---|---|
| ![초기 multicast 경로](test0/initial/flow.png) | ![최적 배치 multicast 경로](test0/best/flow.png) |

## 출처와 검증 방법

- [10차 F 코드](../archive/operators/33f09f74ea/sa_operators.py)로 36코어·12 DRAM에서 단일 LG마다 100회 탐색했습니다. 16개 모델 전체의 단기 비교는 [버전 비교 기록](../archive/v10f/pairs.csv)에서 `iters=10`으로 구분됩니다. 이 폴더의 그림은 `iters=100`인 대표 6개 실행에서 가져왔습니다.
- `initial/`은 시드로 생성한 시작 배치, `best/`는 초기값까지 포함해 해당 실행에서 찾은 최저 EDP 배치입니다. 전역 최적해를 뜻하지 않습니다. 각 폴더에 LP-SM과 로그를 보관했고, 상위에 해당 하드웨어와 Stage 3 입력 그래프를 두었습니다.
- 기본 DSE 로그에는 상세 flit 기록이 없어 초기·최적 LP-SM 12개를 각각 별도 작업 공간에서 `tlm_sim`으로 재실행했습니다. 원 실행과 지연 시간·에너지·EDP 세 값이 모두 일치하는지 확인한 뒤 [NetTLM 시각화 모듈](../nettlm_dse/visualization/)로 그림을 출력했습니다. 상세 라우터 trace를 제외한 주요 CSV와 에너지 내역은 각 배치 폴더에서 볼 수 있습니다.
- 각 배치의 그림 11장과 각 탐색의 [DSE 출력](../term_project_dse/framework/figures.py) 4장으로 구성했습니다. 이미지 편집이나 재작도 없이 출력 PNG의 SHA-256을 확인했습니다. 코어 매핑은 원래 파일명도 그대로 보존했습니다. 다른 일부 그림은 탐색하기 쉽도록 파일명만 통일했습니다.
- [예전 실험 기록](../archive/experiments.md) · [7차 결과](../archive/results-v7/) · [8차 결과](../archive/results-v8/) · [10차 후보별 검증](../archive/v10f/summary.csv) · [전체 코드 이력](../archive/README.md)
