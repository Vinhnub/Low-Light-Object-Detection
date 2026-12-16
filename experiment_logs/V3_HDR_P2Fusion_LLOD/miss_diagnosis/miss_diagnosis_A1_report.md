# Miss Root-Cause Breakdown (`test` | `best_mAP50.pth`)

- **Operating Point:** `conf >= 0.25`, `NMS IoU = 0.6`, `match IoU = 0.50`
- **Totals:** `GT = 7117` | `TP = 5311` | `FP = 1877` | `MISS = 1806` (`P = 73.89%`, `R = 74.62%`, `F1 = 74.25%`)
- **Mean Backbone L2 Energy:** `L02 (160x160) = 0.5433` -> `L04 (80x80) = 0.2616` (Ratio `L04/L02 = 0.4816`)

## 1. Dataset-Wide Miss Cause Breakdown
| Root Cause | Count | % of Miss | Non-Crowd | Crowd (>20% area) | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_conf_0.05_0.25` | 818 | 45.29% | 730 | 88 | 138 | 393 | 287 |
| `suppressed_by_nms` | 77 | 4.26% | 57 | 20 | 2 | 27 | 48 |
| `mislocalized_or_misclassified` | 280 | 15.50% | 240 | 40 | 26 | 114 | 140 |
| `active_p2_lost_at_p3` | 169 | 9.36% | 169 | 0 | 81 | 83 | 5 |
| `weak_p2_p3_activation` | 462 | 25.58% | 426 | 36 | 98 | 218 | 146 |

## 2. NMS IoU Sweep (`conf >= 0.25`)
| NMS IoU | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 5311 | 1877 | 1806 | 73.89% | 74.62% | 74.25% |
| 0.65 | 5316 | 1976 | 1801 | 72.90% | 74.69% | 73.79% |
| 0.7 | 5322 | 2081 | 1795 | 71.89% | 74.78% | 73.31% |

## 3. Confidence Threshold Sweep (`NMS IoU = 0.60`)
| Conf | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 6029 | 7804 | 1088 | 43.58% | 84.71% | 57.56% |
| 0.10 | 5800 | 4478 | 1317 | 56.43% | 81.50% | 66.69% |
| 0.15 | 5617 | 3189 | 1500 | 63.79% | 78.92% | 70.55% |
| 0.20 | 5456 | 2423 | 1661 | 69.25% | 76.66% | 72.77% |
| 0.25 | 5311 | 1877 | 1806 | 73.89% | 74.62% | 74.25% |
| 0.30 | 5158 | 1512 | 1959 | 77.33% | 72.47% | 74.82% |
| 0.40 | 4790 | 977 | 2327 | 83.06% | 67.30% | 74.36% |

## 4. Hard Focus Cases
### `2015_01796` (`GT=29`, `TP=15`, `FP=3`, `MISS=14`, `CrowdGT=0`, `L02=0.6288`, `L04=0.2808`)
- Miss causes: `{'low_conf_0.05_0.25': 8, 'mislocalized_or_misclassified': 3, 'weak_p2_p3_activation': 3}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bottle | `TP` | medium | 1.5% | N | 0.136 | 0.615 | - | 1.12 | 1.11 |
| 1 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.173 | 0.221 | no | 1.18 | 1.11 |
| 2 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.193 | 0.000 | no | 1.19 | 1.05 |
| 3 | Bottle | `low_conf_0.05_0.25` | medium | 1.3% | N | 0.136 | 0.122 | no | 1.18 | 1.05 |
| 4 | Bottle | `TP` | medium | 1.2% | N | 0.199 | 0.752 | - | 1.24 | 1.10 |
| 5 | Bottle | `TP` | medium | 1.3% | N | 0.178 | 0.684 | - | 1.23 | 1.08 |
| 6 | Bottle | `weak_p2_p3_activation` | medium | 1.8% | N | 0.108 | 0.000 | no | 1.24 | 1.12 |
| 7 | Bottle | `TP` | medium | 1.2% | N | 0.192 | 0.564 | - | 1.26 | 1.10 |
| 8 | Bottle | `TP` | medium | 1.2% | N | 0.247 | 0.774 | - | 1.25 | 1.11 |
| 9 | Bottle | `weak_p2_p3_activation` | medium | 0.9% | N | 0.170 | 0.000 | no | 1.24 | 1.07 |
| 10 | Bottle | `TP` | medium | 1.2% | N | 0.292 | 0.844 | - | 1.31 | 1.14 |
| 11 | Bottle | `weak_p2_p3_activation` | medium | 0.9% | N | 0.232 | 0.000 | no | 1.35 | 1.15 |
| 12 | Bottle | `low_conf_0.05_0.25` | medium | 0.8% | N | 0.191 | 0.063 | no | 1.28 | 1.17 |
| 13 | Bottle | `TP` | medium | 1.2% | N | 0.310 | 0.671 | - | 1.34 | 1.15 |
| 14 | Bottle | `low_conf_0.05_0.25` | large | 7.1% | N | 0.112 | 0.054 | no | 1.28 | 1.12 |
| 15 | Bottle | `TP` | medium | 0.9% | N | 0.220 | 0.337 | - | 1.32 | 1.14 |
| 16 | Bottle | `TP` | medium | 1.2% | N | 0.291 | 0.643 | - | 1.31 | 1.20 |
| 17 | Bottle | `low_conf_0.05_0.25` | medium | 0.9% | N | 0.211 | 0.215 | no | 1.27 | 1.11 |
| 18 | Bottle | `TP` | medium | 1.0% | N | 0.222 | 0.684 | - | 1.35 | 1.23 |
| 19 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.165 | 0.146 | no | 1.20 | 1.10 |
| 20 | Bottle | `TP` | medium | 1.1% | N | 0.213 | 0.355 | - | 1.28 | 1.11 |
| 21 | Bottle | `TP` | medium | 1.3% | N | 0.204 | 0.633 | - | 1.27 | 1.13 |
| 22 | Bottle | `TP` | medium | 1.3% | N | 0.215 | 0.615 | - | 1.32 | 1.18 |
| 23 | Bottle | `low_conf_0.05_0.25` | medium | 1.8% | N | 0.059 | 0.073 | no | 1.14 | 1.07 |
| 24 | Bottle | `TP` | medium | 1.1% | N | 0.191 | 0.598 | - | 1.27 | 1.16 |
| 25 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.149 | 0.000 | no | 1.29 | 1.15 |
| 26 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.147 | 0.000 | no | 1.30 | 1.12 |
| 27 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.174 | 0.122 | no | 1.28 | 1.15 |
| 28 | Bottle | `TP` | medium | 1.0% | N | 0.148 | 0.362 | - | 1.25 | 1.12 |

### `2015_02399` (`GT=26`, `TP=8`, `FP=3`, `MISS=18`, `CrowdGT=0`, `L02=0.5619`, `L04=0.2706`)
- Miss causes: `{'active_p2_lost_at_p3': 4, 'mislocalized_or_misclassified': 2, 'low_conf_0.05_0.25': 6, 'weak_p2_p3_activation': 6}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bus | `TP` | medium | 2.4% | N | 0.118 | 0.729 | - | 1.41 | 1.12 |
| 1 | Bus | `TP` | medium | 3.5% | N | 0.056 | 0.695 | - | 1.21 | 1.06 |
| 2 | Bus | `active_p2_lost_at_p3` | small | 0.3% | N | 0.081 | 0.000 | no | 1.43 | 1.10 |
| 3 | Bus | `mislocalized_or_misclassified` | medium | 1.3% | N | 0.030 | 0.015 | no | 1.14 | 1.07 |
| 4 | Car | `low_conf_0.05_0.25` | small | 0.5% | N | 0.025 | 0.053 | no | 1.29 | 1.09 |
| 5 | Car | `TP` | small | 0.5% | N | 0.099 | 0.562 | - | 1.57 | 1.23 |
| 6 | Car | `TP` | small | 0.3% | N | 0.098 | 0.295 | - | 1.57 | 1.19 |
| 7 | Car | `TP` | small | 0.4% | N | 0.104 | 0.703 | - | 1.45 | 1.18 |
| 8 | Car | `low_conf_0.05_0.25` | small | 0.1% | N | 0.064 | 0.196 | no | 1.37 | 1.17 |
| 9 | Car | `active_p2_lost_at_p3` | small | 0.1% | N | 0.105 | 0.000 | no | 1.47 | 1.19 |
| 10 | Car | `active_p2_lost_at_p3` | small | 0.2% | N | 0.095 | 0.000 | no | 1.47 | 1.17 |
| 11 | Car | `low_conf_0.05_0.25` | small | 0.4% | N | 0.049 | 0.086 | no | 1.25 | 1.15 |
| 12 | Car | `TP` | small | 0.4% | N | 0.068 | 0.353 | - | 1.45 | 1.12 |
| 13 | Car | `TP` | small | 0.4% | N | 0.083 | 0.608 | - | 1.39 | 1.17 |
| 14 | People | `low_conf_0.05_0.25` | medium | 0.8% | N | 0.056 | 0.050 | no | 1.32 | 1.15 |
| 15 | People | `weak_p2_p3_activation` | medium | 0.6% | N | 0.028 | 0.000 | no | 1.18 | 1.05 |
| 16 | People | `TP` | small | 0.1% | N | 0.078 | 0.531 | - | 1.21 | 1.21 |
| 17 | People | `mislocalized_or_misclassified` | small | 0.3% | N | 0.167 | 0.000 | no | 1.39 | 1.26 |
| 18 | People | `low_conf_0.05_0.25` | small | 0.1% | N | 0.081 | 0.110 | no | 1.31 | 1.13 |
| 19 | People | `weak_p2_p3_activation` | medium | 0.9% | N | 0.068 | 0.000 | no | 1.21 | 1.08 |
| 20 | People | `active_p2_lost_at_p3` | small | 0.5% | N | 0.122 | 0.000 | no | 1.35 | 1.11 |
| 21 | People | `weak_p2_p3_activation` | medium | 2.9% | N | 0.041 | 0.000 | no | 1.07 | 1.02 |
| 22 | People | `low_conf_0.05_0.25` | small | 0.3% | N | 0.050 | 0.109 | no | 1.19 | 1.02 |
| 23 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.045 | 0.000 | no | 1.19 | 1.06 |
| 24 | People | `weak_p2_p3_activation` | large | 6.0% | N | 0.047 | 0.000 | no | 1.15 | 1.04 |
| 25 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.066 | 0.000 | no | 1.25 | 1.15 |

### `2015_03731` (`GT=1`, `TP=1`, `FP=0`, `MISS=0`, `CrowdGT=1`, `L02=0.4958`, `L04=0.2468`)
- Miss causes: `{}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Cat | `TP` | large | 32.9% | Y | 0.013 | 0.841 | - | 1.00 | 1.00 |
