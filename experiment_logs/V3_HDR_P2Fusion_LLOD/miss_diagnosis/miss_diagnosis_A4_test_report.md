# Miss Root-Cause Breakdown (`test` | `best_mAP50.pth`)

- **Operating Point:** `conf >= 0.25`, `NMS IoU = 0.6`, `match IoU = 0.50`
- **Totals:** `GT = 7117` | `TP = 5385` | `FP = 2272` | `MISS = 1732` (`P = 70.33%`, `R = 75.66%`, `F1 = 72.9%`)
- **Mean Backbone L2 Energy:** `L02 (160x160) = 0.5561` -> `L04 (80x80) = 0.2663` (Ratio `L04/L02 = 0.4789`)

## 1. Dataset-Wide Miss Cause Breakdown
| Root Cause | Count | % of Miss | Non-Crowd | Crowd (>20% area) | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_conf_0.05_0.25` | 710 | 40.99% | 629 | 81 | 138 | 318 | 254 |
| `suppressed_by_nms` | 106 | 6.12% | 82 | 24 | 8 | 45 | 53 |
| `mislocalized_or_misclassified` | 287 | 16.57% | 246 | 41 | 29 | 122 | 136 |
| `active_p2_lost_at_p3` | 165 | 9.53% | 165 | 0 | 87 | 74 | 4 |
| `weak_p2_p3_activation` | 464 | 26.79% | 423 | 41 | 114 | 218 | 132 |

## 2. NMS IoU Sweep (`conf >= 0.25`)
| NMS IoU | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 5385 | 2272 | 1732 | 70.33% | 75.66% | 72.90% |
| 0.65 | 5397 | 2396 | 1720 | 69.25% | 75.83% | 72.39% |
| 0.7 | 5403 | 2590 | 1714 | 67.60% | 75.92% | 71.52% |

## 3. Confidence Threshold Sweep (`NMS IoU = 0.60`)
| Conf | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 6054 | 8510 | 1063 | 41.57% | 85.06% | 55.85% |
| 0.10 | 5847 | 5194 | 1270 | 52.96% | 82.16% | 64.40% |
| 0.15 | 5692 | 3736 | 1425 | 60.37% | 79.98% | 68.81% |
| 0.20 | 5536 | 2893 | 1581 | 65.68% | 77.79% | 71.22% |
| 0.25 | 5385 | 2272 | 1732 | 70.33% | 75.66% | 72.90% |
| 0.30 | 5252 | 1825 | 1865 | 74.21% | 73.80% | 74.00% |
| 0.40 | 4947 | 1199 | 2170 | 80.49% | 69.51% | 74.60% |

## 4. Hard Focus Cases
### `2015_01796` (`GT=29`, `TP=20`, `FP=11`, `MISS=9`, `CrowdGT=0`, `L02=0.642`, `L04=0.2867`)
- Miss causes: `{'mislocalized_or_misclassified': 2, 'low_conf_0.05_0.25': 6, 'weak_p2_p3_activation': 1}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bottle | `TP` | medium | 1.5% | N | 0.136 | 0.820 | - | 1.12 | 1.12 |
| 1 | Bottle | `TP` | medium | 1.2% | N | 0.173 | 0.372 | - | 1.17 | 1.11 |
| 2 | Bottle | `TP` | medium | 1.2% | N | 0.193 | 0.277 | - | 1.18 | 1.05 |
| 3 | Bottle | `TP` | medium | 1.3% | N | 0.136 | 0.557 | - | 1.17 | 1.06 |
| 4 | Bottle | `TP` | medium | 1.2% | N | 0.199 | 0.779 | - | 1.23 | 1.10 |
| 5 | Bottle | `TP` | medium | 1.3% | N | 0.178 | 0.819 | - | 1.22 | 1.07 |
| 6 | Bottle | `mislocalized_or_misclassified` | medium | 1.8% | N | 0.108 | 0.000 | no | 1.23 | 1.12 |
| 7 | Bottle | `TP` | medium | 1.2% | N | 0.192 | 0.751 | - | 1.25 | 1.09 |
| 8 | Bottle | `TP` | medium | 1.2% | N | 0.247 | 0.845 | - | 1.24 | 1.11 |
| 9 | Bottle | `low_conf_0.05_0.25` | medium | 0.9% | N | 0.170 | 0.077 | no | 1.23 | 1.06 |
| 10 | Bottle | `TP` | medium | 1.2% | N | 0.292 | 0.842 | - | 1.30 | 1.14 |
| 11 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.232 | 0.000 | no | 1.34 | 1.14 |
| 12 | Bottle | `TP` | medium | 0.8% | N | 0.191 | 0.370 | - | 1.27 | 1.17 |
| 13 | Bottle | `TP` | medium | 1.2% | N | 0.310 | 0.839 | - | 1.32 | 1.15 |
| 14 | Bottle | `TP` | large | 7.1% | N | 0.112 | 0.439 | - | 1.27 | 1.12 |
| 15 | Bottle | `TP` | medium | 0.9% | N | 0.220 | 0.598 | - | 1.31 | 1.14 |
| 16 | Bottle | `TP` | medium | 1.2% | N | 0.291 | 0.851 | - | 1.30 | 1.20 |
| 17 | Bottle | `TP` | medium | 0.9% | N | 0.211 | 0.321 | - | 1.26 | 1.11 |
| 18 | Bottle | `TP` | medium | 1.0% | N | 0.222 | 0.873 | - | 1.33 | 1.23 |
| 19 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.165 | 0.139 | no | 1.19 | 1.09 |
| 20 | Bottle | `TP` | medium | 1.1% | N | 0.213 | 0.760 | - | 1.26 | 1.11 |
| 21 | Bottle | `TP` | medium | 1.3% | N | 0.204 | 0.774 | - | 1.26 | 1.13 |
| 22 | Bottle | `TP` | medium | 1.3% | N | 0.215 | 0.633 | - | 1.31 | 1.17 |
| 23 | Bottle | `weak_p2_p3_activation` | medium | 1.8% | N | 0.059 | 0.000 | no | 1.13 | 1.06 |
| 24 | Bottle | `TP` | medium | 1.1% | N | 0.191 | 0.568 | - | 1.26 | 1.17 |
| 25 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.149 | 0.185 | no | 1.28 | 1.15 |
| 26 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.147 | 0.105 | no | 1.29 | 1.12 |
| 27 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.174 | 0.107 | no | 1.27 | 1.15 |
| 28 | Bottle | `low_conf_0.05_0.25` | medium | 1.0% | N | 0.148 | 0.194 | no | 1.24 | 1.12 |

### `2015_02399` (`GT=26`, `TP=8`, `FP=6`, `MISS=18`, `CrowdGT=0`, `L02=0.5732`, `L04=0.2758`)
- Miss causes: `{'active_p2_lost_at_p3': 4, 'mislocalized_or_misclassified': 1, 'weak_p2_p3_activation': 8, 'low_conf_0.05_0.25': 5}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bus | `TP` | medium | 2.4% | N | 0.118 | 0.715 | - | 1.41 | 1.12 |
| 1 | Bus | `TP` | medium | 3.5% | N | 0.056 | 0.625 | - | 1.22 | 1.07 |
| 2 | Bus | `active_p2_lost_at_p3` | small | 0.3% | N | 0.081 | 0.000 | no | 1.42 | 1.10 |
| 3 | Bus | `mislocalized_or_misclassified` | medium | 1.3% | N | 0.030 | 0.009 | no | 1.15 | 1.08 |
| 4 | Car | `weak_p2_p3_activation` | small | 0.5% | N | 0.025 | 0.000 | no | 1.29 | 1.10 |
| 5 | Car | `TP` | small | 0.5% | N | 0.099 | 0.752 | - | 1.56 | 1.23 |
| 6 | Car | `TP` | small | 0.3% | N | 0.098 | 0.642 | - | 1.57 | 1.21 |
| 7 | Car | `TP` | small | 0.4% | N | 0.104 | 0.843 | - | 1.45 | 1.18 |
| 8 | Car | `low_conf_0.05_0.25` | small | 0.1% | N | 0.064 | 0.077 | no | 1.37 | 1.17 |
| 9 | Car | `active_p2_lost_at_p3` | small | 0.1% | N | 0.105 | 0.000 | no | 1.44 | 1.18 |
| 10 | Car | `active_p2_lost_at_p3` | small | 0.2% | N | 0.095 | 0.000 | no | 1.46 | 1.17 |
| 11 | Car | `low_conf_0.05_0.25` | small | 0.4% | N | 0.049 | 0.076 | no | 1.26 | 1.15 |
| 12 | Car | `TP` | small | 0.4% | N | 0.068 | 0.572 | - | 1.44 | 1.12 |
| 13 | Car | `TP` | small | 0.4% | N | 0.083 | 0.756 | - | 1.38 | 1.19 |
| 14 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.056 | 0.000 | no | 1.32 | 1.16 |
| 15 | People | `weak_p2_p3_activation` | medium | 0.6% | N | 0.028 | 0.000 | no | 1.18 | 1.04 |
| 16 | People | `TP` | small | 0.1% | N | 0.078 | 0.421 | - | 1.23 | 1.22 |
| 17 | People | `low_conf_0.05_0.25` | small | 0.3% | N | 0.167 | 0.074 | no | 1.39 | 1.27 |
| 18 | People | `low_conf_0.05_0.25` | small | 0.1% | N | 0.081 | 0.114 | no | 1.32 | 1.13 |
| 19 | People | `weak_p2_p3_activation` | medium | 0.9% | N | 0.068 | 0.000 | no | 1.22 | 1.08 |
| 20 | People | `active_p2_lost_at_p3` | small | 0.5% | N | 0.122 | 0.000 | no | 1.35 | 1.11 |
| 21 | People | `weak_p2_p3_activation` | medium | 2.9% | N | 0.041 | 0.000 | no | 1.08 | 1.03 |
| 22 | People | `low_conf_0.05_0.25` | small | 0.3% | N | 0.050 | 0.073 | no | 1.20 | 1.02 |
| 23 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.045 | 0.000 | no | 1.20 | 1.05 |
| 24 | People | `weak_p2_p3_activation` | large | 6.0% | N | 0.047 | 0.000 | no | 1.16 | 1.04 |
| 25 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.066 | 0.000 | no | 1.25 | 1.15 |

### `2015_03731` (`GT=1`, `TP=1`, `FP=0`, `MISS=0`, `CrowdGT=1`, `L02=0.5044`, `L04=0.2491`)
- Miss causes: `{}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Cat | `TP` | large | 32.9% | Y | 0.013 | 0.875 | - | 1.00 | 1.01 |
