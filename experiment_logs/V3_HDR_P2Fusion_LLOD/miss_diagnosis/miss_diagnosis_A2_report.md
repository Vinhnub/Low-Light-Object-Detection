# Miss Root-Cause Breakdown (`test` | `best_mAP50.pth`)

- **Operating Point:** `conf >= 0.25`, `NMS IoU = 0.6`, `match IoU = 0.50`
- **Totals:** `GT = 7117` | `TP = 5169` | `FP = 1839` | `MISS = 1948` (`P = 73.76%`, `R = 72.63%`, `F1 = 73.19%`)
- **Mean Backbone L2 Energy:** `L02 (160x160) = 0.549` -> `L04 (80x80) = 0.2643` (Ratio `L04/L02 = 0.4814`)

## 1. Dataset-Wide Miss Cause Breakdown
| Root Cause | Count | % of Miss | Non-Crowd | Crowd (>20% area) | Small | Medium | Large |
|---|---:|---:|---:|---:|---:|---:|---:|
| `low_conf_0.05_0.25` | 841 | 43.17% | 733 | 108 | 142 | 370 | 329 |
| `suppressed_by_nms` | 85 | 4.36% | 67 | 18 | 4 | 35 | 46 |
| `mislocalized_or_misclassified` | 348 | 17.86% | 284 | 64 | 25 | 141 | 182 |
| `active_p2_lost_at_p3` | 176 | 9.03% | 176 | 0 | 88 | 84 | 4 |
| `weak_p2_p3_activation` | 498 | 25.56% | 468 | 30 | 109 | 252 | 137 |

## 2. NMS IoU Sweep (`conf >= 0.25`)
| NMS IoU | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 5169 | 1839 | 1948 | 73.76% | 72.63% | 73.19% |
| 0.65 | 5178 | 1913 | 1939 | 73.02% | 72.76% | 72.89% |
| 0.7 | 5185 | 2033 | 1932 | 71.83% | 72.85% | 72.34% |

## 3. Confidence Threshold Sweep (`NMS IoU = 0.60`)
| Conf | TP | FP | FN (Miss) | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 5935 | 6886 | 1182 | 46.29% | 83.39% | 59.53% |
| 0.10 | 5701 | 4254 | 1416 | 57.27% | 80.10% | 66.79% |
| 0.15 | 5485 | 3046 | 1632 | 64.29% | 77.07% | 70.10% |
| 0.20 | 5316 | 2335 | 1801 | 69.48% | 74.69% | 71.99% |
| 0.25 | 5169 | 1839 | 1948 | 73.76% | 72.63% | 73.19% |
| 0.30 | 5028 | 1499 | 2089 | 77.03% | 70.65% | 73.70% |
| 0.40 | 4714 | 1007 | 2403 | 82.40% | 66.24% | 73.44% |

## 4. Hard Focus Cases
### `2015_01796` (`GT=29`, `TP=4`, `FP=1`, `MISS=25`, `CrowdGT=0`, `L02=0.6332`, `L04=0.2835`)
- Miss causes: `{'low_conf_0.05_0.25': 6, 'mislocalized_or_misclassified': 16, 'weak_p2_p3_activation': 3}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bottle | `low_conf_0.05_0.25` | medium | 1.5% | N | 0.136 | 0.181 | no | 1.12 | 1.11 |
| 1 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.173 | 0.000 | no | 1.18 | 1.11 |
| 2 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.193 | 0.000 | no | 1.18 | 1.05 |
| 3 | Bottle | `mislocalized_or_misclassified` | medium | 1.3% | N | 0.136 | 0.000 | no | 1.17 | 1.05 |
| 4 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.199 | 0.090 | no | 1.24 | 1.10 |
| 5 | Bottle | `mislocalized_or_misclassified` | medium | 1.3% | N | 0.178 | 0.000 | no | 1.22 | 1.08 |
| 6 | Bottle | `weak_p2_p3_activation` | medium | 1.8% | N | 0.108 | 0.000 | no | 1.23 | 1.11 |
| 7 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.192 | 0.000 | no | 1.25 | 1.10 |
| 8 | Bottle | `low_conf_0.05_0.25` | medium | 1.2% | N | 0.247 | 0.114 | no | 1.24 | 1.11 |
| 9 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.170 | 0.000 | no | 1.23 | 1.06 |
| 10 | Bottle | `TP` | medium | 1.2% | N | 0.292 | 0.496 | - | 1.30 | 1.14 |
| 11 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.232 | 0.000 | no | 1.34 | 1.14 |
| 12 | Bottle | `mislocalized_or_misclassified` | medium | 0.8% | N | 0.191 | 0.000 | no | 1.27 | 1.17 |
| 13 | Bottle | `TP` | medium | 1.2% | N | 0.310 | 0.271 | - | 1.32 | 1.15 |
| 14 | Bottle | `mislocalized_or_misclassified` | large | 7.1% | N | 0.112 | 0.000 | no | 1.27 | 1.11 |
| 15 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.220 | 0.000 | no | 1.31 | 1.14 |
| 16 | Bottle | `TP` | medium | 1.2% | N | 0.291 | 0.387 | - | 1.30 | 1.20 |
| 17 | Bottle | `mislocalized_or_misclassified` | medium | 0.9% | N | 0.211 | 0.000 | no | 1.25 | 1.11 |
| 18 | Bottle | `TP` | medium | 1.0% | N | 0.222 | 0.550 | - | 1.34 | 1.23 |
| 19 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.165 | 0.000 | no | 1.20 | 1.09 |
| 20 | Bottle | `low_conf_0.05_0.25` | medium | 1.1% | N | 0.213 | 0.141 | no | 1.27 | 1.12 |
| 21 | Bottle | `low_conf_0.05_0.25` | medium | 1.3% | N | 0.204 | 0.156 | no | 1.27 | 1.13 |
| 22 | Bottle | `low_conf_0.05_0.25` | medium | 1.3% | N | 0.215 | 0.118 | no | 1.31 | 1.18 |
| 23 | Bottle | `weak_p2_p3_activation` | medium | 1.8% | N | 0.059 | 0.000 | no | 1.13 | 1.06 |
| 24 | Bottle | `weak_p2_p3_activation` | medium | 1.1% | N | 0.191 | 0.000 | no | 1.26 | 1.16 |
| 25 | Bottle | `mislocalized_or_misclassified` | medium | 1.2% | N | 0.149 | 0.000 | no | 1.28 | 1.15 |
| 26 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.147 | 0.000 | no | 1.29 | 1.12 |
| 27 | Bottle | `mislocalized_or_misclassified` | medium | 1.1% | N | 0.174 | 0.000 | no | 1.27 | 1.15 |
| 28 | Bottle | `mislocalized_or_misclassified` | medium | 1.0% | N | 0.148 | 0.000 | no | 1.24 | 1.12 |

### `2015_02399` (`GT=26`, `TP=5`, `FP=4`, `MISS=21`, `CrowdGT=0`, `L02=0.5669`, `L04=0.2757`)
- Miss causes: `{'active_p2_lost_at_p3': 5, 'weak_p2_p3_activation': 11, 'low_conf_0.05_0.25': 5}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Bus | `TP` | medium | 2.4% | N | 0.118 | 0.867 | - | 1.40 | 1.11 |
| 1 | Bus | `TP` | medium | 3.5% | N | 0.056 | 0.619 | - | 1.21 | 1.05 |
| 2 | Bus | `active_p2_lost_at_p3` | small | 0.3% | N | 0.081 | 0.000 | no | 1.41 | 1.08 |
| 3 | Bus | `weak_p2_p3_activation` | medium | 1.3% | N | 0.030 | 0.006 | no | 1.14 | 1.06 |
| 4 | Car | `active_p2_lost_at_p3` | small | 0.5% | N | 0.025 | 0.000 | no | 1.29 | 1.07 |
| 5 | Car | `TP` | small | 0.5% | N | 0.099 | 0.557 | - | 1.56 | 1.22 |
| 6 | Car | `low_conf_0.05_0.25` | small | 0.3% | N | 0.098 | 0.216 | no | 1.55 | 1.19 |
| 7 | Car | `TP` | small | 0.4% | N | 0.104 | 0.711 | - | 1.44 | 1.17 |
| 8 | Car | `weak_p2_p3_activation` | small | 0.1% | N | 0.064 | 0.000 | no | 1.36 | 1.16 |
| 9 | Car | `active_p2_lost_at_p3` | small | 0.1% | N | 0.105 | 0.000 | no | 1.46 | 1.18 |
| 10 | Car | `active_p2_lost_at_p3` | small | 0.2% | N | 0.095 | 0.000 | no | 1.46 | 1.16 |
| 11 | Car | `weak_p2_p3_activation` | small | 0.4% | N | 0.049 | 0.000 | no | 1.25 | 1.14 |
| 12 | Car | `low_conf_0.05_0.25` | small | 0.4% | N | 0.068 | 0.129 | no | 1.44 | 1.11 |
| 13 | Car | `low_conf_0.05_0.25` | small | 0.4% | N | 0.083 | 0.124 | no | 1.38 | 1.15 |
| 14 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.056 | 0.000 | no | 1.31 | 1.14 |
| 15 | People | `weak_p2_p3_activation` | medium | 0.6% | N | 0.028 | 0.000 | no | 1.17 | 1.04 |
| 16 | People | `TP` | small | 0.1% | N | 0.078 | 0.481 | - | 1.20 | 1.19 |
| 17 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.167 | 0.000 | no | 1.39 | 1.25 |
| 18 | People | `low_conf_0.05_0.25` | small | 0.1% | N | 0.081 | 0.078 | no | 1.30 | 1.11 |
| 19 | People | `weak_p2_p3_activation` | medium | 0.9% | N | 0.068 | 0.000 | no | 1.20 | 1.06 |
| 20 | People | `active_p2_lost_at_p3` | small | 0.5% | N | 0.122 | 0.000 | no | 1.34 | 1.10 |
| 21 | People | `weak_p2_p3_activation` | medium | 2.9% | N | 0.041 | 0.000 | no | 1.07 | 1.00 |
| 22 | People | `low_conf_0.05_0.25` | small | 0.3% | N | 0.050 | 0.067 | no | 1.19 | 1.01 |
| 23 | People | `weak_p2_p3_activation` | medium | 0.8% | N | 0.045 | 0.000 | no | 1.19 | 1.04 |
| 24 | People | `weak_p2_p3_activation` | large | 6.0% | N | 0.047 | 0.000 | no | 1.14 | 1.02 |
| 25 | People | `weak_p2_p3_activation` | small | 0.3% | N | 0.066 | 0.000 | no | 1.24 | 1.14 |

### `2015_03731` (`GT=1`, `TP=1`, `FP=0`, `MISS=0`, `CrowdGT=1`, `L02=0.502`, `L04=0.2475`)
- Miss causes: `{}`
| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |
|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|
| 0 | Cat | `TP` | large | 32.9% | Y | 0.013 | 0.839 | - | 1.00 | 0.99 |
