# Miss Root-Cause Breakdown (`test` | `best_mAP50.pth`)

- **Operating Point:** `conf >= 0.25`, `NMS IoU = 0.6`, `match IoU = 0.50`
- **Totals:** `GT = 7117` | `TP = 5449` | `FP = 2495` | `MISS = 1668` (`P = 68.59%`, `R = 76.56%`, `F1 = 72.36%`)
- **Mean Backbone L2 Energy:** `L02 (160x160) = 0.5519` -> `L04 (80x80) = 0.2659` (Ratio `L04/L02 = 0.4818`)

## 1. Dataset-Wide Miss Cause Breakdown
| Root Cause | Count | % of Miss | Non-Crowd | Crowd (>20% area) | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_conf_0.05_0.25` | 789 | 47.30% | 711 | 78 | 161 | 375 | 253 |
| `suppressed_by_nms` | 97 | 5.82% | 71 | 26 | 2 | 40 | 55 |
| `mislocalized_or_misclassified` | 272 | 16.31% | 246 | 26 | 30 | 114 | 128 |
| `active_p2_lost_at_p3` | 142 | 8.51% | 142 | 0 | 74 | 64 | 4 |
| `weak_p2_p3_activation` | 368 | 22.06% | 345 | 23 | 90 | 180 | 98 |

## 2. NMS IoU Sweep (`conf >= 0.25`)
| NMS IoU | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 5449 | 2495 | 1668 | 68.59% | 76.56% | 72.36% |
| 0.65 | 5455 | 2673 | 1662 | 67.11% | 76.65% | 71.56% |
| 0.7 | 5464 | 2907 | 1653 | 65.27% | 76.77% | 70.56% |

## 3. Confidence Threshold Sweep (`NMS IoU = 0.60`)
| Conf | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 6171 | 13021 | 946 | 32.15% | 86.71% | 46.91% |
| 0.10 | 5953 | 7166 | 1164 | 45.38% | 83.64% | 58.84% |
| 0.15 | 5774 | 4737 | 1343 | 54.93% | 81.13% | 65.51% |
| 0.20 | 5605 | 3345 | 1512 | 62.63% | 78.76% | 69.77% |
| 0.25 | 5449 | 2495 | 1668 | 68.59% | 76.56% | 72.36% |
| 0.30 | 5284 | 1925 | 1833 | 73.30% | 74.24% | 73.77% |
| 0.40 | 4896 | 1124 | 2221 | 81.33% | 68.79% | 74.54% |

## 4. Hard Focus Cases
### `2015_01796` (`GT=29`, `TP=12`, `FP=20`, `MISS=17`, `CrowdGT=0`, `L02=0.6379`, `L04=0.2856`)
- Miss causes: `{'low_conf_0.05_0.25': 10, 'mislocalized_or_misclassified': 7}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bottle | `TP` | medium | 1.5% | N | 0.136 | 0.473 | - | 1.12 | 1.11 |
| 1 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.173 | 0.066 | no | 1.17 | 1.10 |
| 2 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.193 | 0.103 | no | 1.18 | 1.05 |
| 3 | Bottle | `low_conf_0.05_0.25` | medium | 1.3% | N | 0.136 | 0.118 | no | 1.17 | 1.05 |
| 4 | Bottle | `TP` | medium | 1.2% | N | 0.199 | 0.409 | - | 1.23 | 1.09 |
| 5 | Bottle | `TP` | medium | 1.3% | N | 0.178 | 0.409 | - | 1.22 | 1.07 |
| 6 | Bottle | `low_conf_0.05_0.25` | medium | 1.8% | N | 0.108 | 0.115 | no | 1.23 | 1.11 |
| 7 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.192 | 0.117 | no | 1.25 | 1.09 |
| 8 | Bottle | `TP` | medium | 1.2% | N | 0.247 | 0.286 | - | 1.24 | 1.11 |
| 9 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.170 | 0.000 | no | 1.23 | 1.06 |
| 10 | Bottle | `TP` | medium | 1.2% | N | 0.292 | 0.372 | - | 1.29 | 1.14 |
| 11 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.232 | 0.000 | no | 1.33 | 1.14 |
| 12 | Bottle | `mislocalized_or_misclassified` | medium | 0.8% | N | 0.191 | 0.000 | no | 1.26 | 1.17 |
| 13 | Bottle | `TP` | medium | 1.2% | N | 0.310 | 0.363 | - | 1.32 | 1.15 |
| 14 | Bottle | `TP` | large | 7.1% | N | 0.112 | 0.472 | - | 1.27 | 1.11 |
| 15 | Bottle | `low_conf_0.05_0.25` | medium | 0.9% | N | 0.220 | 0.093 | no | 1.31 | 1.14 |
| 16 | Bottle | `TP` | medium | 1.2% | N | 0.291 | 0.572 | - | 1.30 | 1.20 |
| 17 | Bottle | `low_conf_0.05_0.25` | medium | 0.9% | N | 0.211 | 0.052 | no | 1.25 | 1.10 |
| 18 | Bottle | `TP` | medium | 1.0% | N | 0.222 | 0.582 | - | 1.33 | 1.23 |
| 19 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.165 | 0.090 | no | 1.19 | 1.09 |
| 20 | Bottle | `TP` | medium | 1.1% | N | 0.213 | 0.393 | - | 1.27 | 1.11 |
| 21 | Bottle | `TP` | medium | 1.3% | N | 0.204 | 0.280 | - | 1.26 | 1.13 |
| 22 | Bottle | `TP` | medium | 1.3% | N | 0.215 | 0.279 | - | 1.30 | 1.17 |
| 23 | Bottle | `low_conf_0.05_0.25` | medium | 1.8% | N | 0.059 | 0.147 | no | 1.13 | 1.06 |
| 24 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.191 | 0.148 | no | 1.25 | 1.16 |
| 25 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.149 | 0.000 | no | 1.28 | 1.14 |
| 26 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.147 | 0.000 | no | 1.28 | 1.12 |
| 27 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.174 | 0.000 | no | 1.27 | 1.15 |
| 28 | Bottle | `mislocalized_or_misclassified` | medium | 1.0% | N | 0.148 | 0.000 | no | 1.23 | 1.12 |

### `2015_02399` (`GT=26`, `TP=8`, `FP=3`, `MISS=18`, `CrowdGT=0`, `L02=0.5696`, `L04=0.2767`)
- Miss causes: `{'active_p2_lost_at_p3': 5, 'low_conf_0.05_0.25': 4, 'weak_p2_p3_activation': 9}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bus | `TP` | medium | 2.4% | N | 0.118 | 0.708 | - | 1.41 | 1.11 |
| 1 | Bus | `TP` | medium | 3.5% | N | 0.056 | 0.657 | - | 1.22 | 1.06 |
| 2 | Bus | `active_p2_lost_at_p3` | small | 0.3% | N | 0.081 | 0.000 | no | 1.41 | 1.09 |
| 3 | Bus | `low_conf_0.05_0.25` | medium | 1.3% | N | 0.030 | 0.092 | no | 1.14 | 1.06 |
| 4 | Car | `low_conf_0.05_0.25` | small | 0.5% | N | 0.025 | 0.103 | no | 1.29 | 1.09 |
| 5 | Car | `TP` | small | 0.5% | N | 0.099 | 0.624 | - | 1.56 | 1.23 |
| 6 | Car | `TP` | small | 0.3% | N | 0.098 | 0.490 | - | 1.56 | 1.19 |
| 7 | Car | `TP` | small | 0.4% | N | 0.104 | 0.683 | - | 1.44 | 1.17 |
| 8 | Car | `low_conf_0.05_0.25` | small | 0.1% | N | 0.064 | 0.113 | no | 1.37 | 1.17 |
| 9 | Car | `active_p2_lost_at_p3` | small | 0.1% | N | 0.105 | 0.000 | no | 1.45 | 1.17 |
| 10 | Car | `active_p2_lost_at_p3` | small | 0.2% | N | 0.095 | 0.000 | no | 1.45 | 1.16 |
| 11 | Car | `low_conf_0.05_0.25` | small | 0.4% | N | 0.049 | 0.177 | no | 1.26 | 1.15 |
| 12 | Car | `TP` | small | 0.4% | N | 0.068 | 0.478 | - | 1.44 | 1.11 |
| 13 | Car | `TP` | small | 0.4% | N | 0.083 | 0.565 | - | 1.38 | 1.17 |
| 14 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.056 | 0.025 | no | 1.31 | 1.14 |
| 15 | People | `weak_p2_p3_activation` | medium | 0.6% | N | 0.028 | 0.000 | no | 1.18 | 1.04 |
| 16 | People | `TP` | small | 0.1% | N | 0.078 | 0.373 | - | 1.22 | 1.21 |
| 17 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.167 | 0.000 | no | 1.38 | 1.25 |
| 18 | People | `weak_p2_p3_activation` | small | 0.1% | N | 0.081 | 0.000 | no | 1.31 | 1.12 |
| 19 | People | `weak_p2_p3_activation` | medium | 0.9% | N | 0.068 | 0.000 | no | 1.21 | 1.07 |
| 20 | People | `active_p2_lost_at_p3` | small | 0.5% | N | 0.122 | 0.000 | no | 1.34 | 1.11 |
| 21 | People | `weak_p2_p3_activation` | medium | 2.9% | N | 0.041 | 0.000 | no | 1.08 | 1.01 |
| 22 | People | `active_p2_lost_at_p3` | small | 0.3% | N | 0.050 | 0.000 | no | 1.20 | 1.02 |
| 23 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.045 | 0.000 | no | 1.19 | 1.05 |
| 24 | People | `weak_p2_p3_activation` | large | 6.0% | N | 0.047 | 0.000 | no | 1.15 | 1.03 |
| 25 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.066 | 0.000 | no | 1.24 | 1.14 |

### `2015_03731` (`GT=1`, `TP=1`, `FP=0`, `MISS=0`, `CrowdGT=1`, `L02=0.5016`, `L04=0.2496`)
- Miss causes: `{}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Cat | `TP` | large | 32.9% | Y | 0.013 | 0.917 | - | 1.00 | 0.99 |
