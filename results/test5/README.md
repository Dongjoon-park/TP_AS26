# Qwen2-0.5B · Gated FFN

[전체 결과](../README.md) · [탐색 기록](history.csv) · [레이어 그래프](stage_3_layer_grouping/layer_group_2.json) · [하드웨어](hardware.json)

시드를 **106125** 값으로 설정해 후보 100개를 평가했습니다. **99회차**에 이 실행의 최저 EDP를 처음 기록했습니다. 초기 대비 감소율은 **23.23%**입니다.

| 지표 | 초기 | 최저 EDP 배치 | 감소율 |
|---|---:|---:|---:|
| EDP (mJ·ns) | 160,262.84 | 123,037.90 | +23.23% |
| 지연 시간 (ns) | 200,033 | 200,033 | +0.00% |
| 에너지 (mJ) | 0.801182 | 0.615088 | +23.23% |
| NoC flit-hop | 2,121,584 | 1,288,516 | +39.27% |
| NoP flit-hop | 259,329 | 57,962 | +77.65% |
| NoC 에너지 (pJ) | 217,250,202 | 131,944,038 | +39.27% |
| NoP 에너지 (pJ) | 159,331,738 | 35,611,853 | +77.65% |

감소율이 음수이면 해당 지표가 증가했습니다. EDP는 전체 에너지와 지연 시간의 곱입니다. 각 그림의 축과 색 범례는 배치별로 따로 확인하세요.

## 레이어별 코어 및 분할 변화

| 레이어 | 초기 코어 수 | 최적 코어 수 | 초기 분할 | 최적 분할 |
|---|---:|---:|---|---|
| add_1 | 1 | 1 | [1, 1, 1] | [1, 1, 1] |
| down_proj | 11 | 11 | [1, 11, 1] | [1, 11, 1] |
| gate_proj | 11 | 11 | [1, 1, 11] | [1, 11, 1] |
| mul | 2 | 2 | [1, 2, 1] | [1, 2, 1] |
| up_proj | 11 | 11 | [1, 1, 11] | [1, 11, 1] |

[초기 LP-SM](initial/LP-SM.json) · [최저 EDP LP-SM](best/LP-SM.json) · [초기 로그](initial/) · [최저 EDP 로그](best/)

## 코어·DRAM 매핑

각 셀은 물리 라우터입니다. 대괄호 안은 파티션 인덱스이고 화살표 뒤는 라우터 ID입니다. 같은 색이라도 파티션 순서가 바뀔 수 있습니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 코어·DRAM 매핑](initial/layer_mapping_partition_LG2.png) | ![최적 코어·DRAM 매핑](best/layer_mapping_partition_LG2.png) |

## 논리 배치

레이어와 입출력 텐서별 배치의 전체 윤곽입니다. 실제 데이터 범위는 LP-SM의 partition_dims와 함께 확인합니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 논리 배치](initial/layer_mapping_LG2.png) | ![최적 논리 배치](best/layer_mapping_LG2.png) |

## 링크 전송량

방향별 누적 바이트입니다. 전송량이 많은 경로와 시뮬레이션 종료 직전까지 사용된 경로를 구분합니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 링크 전송량](initial/traffic_heatmap_traffic.png) | ![최적 링크 전송량](best/traffic_heatmap_traffic.png) |

## 마지막 전송 시각

해당 방향으로 마지막 flit이 지나간 시각(ns)입니다. 한 패킷의 지연 시간이 아닙니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 마지막 전송 시각](initial/traffic_heatmap_simulation.png) | ![최적 마지막 전송 시각](best/traffic_heatmap_simulation.png) |

## 대표 통신 경로

목적지 수가 가장 많은 흐름을 선택했습니다. 동률이면 전송량이 큰 흐름, 다시 동률이면 ID가 작은 흐름을 사용했습니다. 두 그림은 서로 다른 흐름일 수 있습니다.

초기 · [add_output](initial/flowID.csv) · flow 6 · 8 → 42/26/1/41/20/37/25/36/10/4/45/46/9/17/22/6/3/34/2/13/14/12/11 · 76,608 B

최저 EDP · [add_output](best/flowID.csv) · flow 6 · 8 → 2/10/17 · 21,056 B

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 대표 통신 경로](initial/flow.png) | ![최적 대표 통신 경로](best/flow.png) |

## 구성 요소별 실행 시간

각 구성 요소의 Load·Compute·Store 구간을 비교합니다. 병렬 실행되므로 막대의 합을 그룹 지연 시간으로 해석할 수 없습니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 구성 요소별 실행 시간](initial/time_breakdown.png) | ![최적 구성 요소별 실행 시간](best/time_breakdown.png) |

## 흐름별 평균 지연

각 flow의 주입·도착 시각 차이를 flit과 목적지에 걸쳐 평균합니다. 재분할된 두 배치에서 같은 flow 번호가 같은 데이터를 뜻하지 않을 수 있습니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 흐름별 평균 지연](initial/packet_latency.png) | ![최적 흐름별 평균 지연](best/packet_latency.png) |

## 시간에 따른 평균 지연

가로축은 시뮬레이션 시간(ns)입니다. SA 반복 번호와 구분해 일시적인 지연 증가 구간을 살펴봅니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 시간에 따른 평균 지연](initial/moving_average.png) | ![최적 시간에 따른 평균 지연](best/moving_average.png) |

## 분석 모델의 링크 지연

트래픽과 대역폭에서 추정한 서비스 시간입니다. 실측 마지막 전송 시각과 직접 빼서 대기 시간을 구할 수 없습니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 분석 모델의 링크 지연](initial/traffic_heatmap_analytical.png) | ![최적 분석 모델의 링크 지연](best/traffic_heatmap_analytical.png) |

## 전체 Roofline

연산 집약도와 처리 성능의 관계를 보여줍니다. 연산량 대비 메모리 이동 부담을 확인합니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 전체 Roofline](initial/roofline_all.png) | ![최적 전체 Roofline](best/roofline_all.png) |

## 코어별 Roofline

코어별 처리 성능 분포를 비교해 낮은 처리량이 특정 코어에 집중됐는지 확인합니다.

| 초기 | 최저 EDP 배치 |
|---|---|
| ![초기 코어별 Roofline](initial/roofline_per_core.png) | ![최적 코어별 Roofline](best/roofline_per_core.png) |

## SA 탐색 이력

수렴 곡선의 기준은 워크스페이스 LP-SM입니다. 표의 감소율은 이 시드에서 생성한 초기 배치를 기준으로 합니다.

![최저 EDP 추이](search/convergence.png)

![연산자 선택 빈도](search/operator_selection.png)

![수락과 거절](search/operator_acceptance.png)

![수락된 이동의 개선율](search/operator_improvement.png)
