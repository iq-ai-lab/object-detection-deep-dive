# 03. mAP 계산의 정확한 수학

## 🎯 핵심 질문

- Precision-Recall curve 가 detection 평가의 핵심인 이유는? Single-class 시 어떻게 그려지는가?
- $\text{AP} = \int_0^1 p(r) \, dr$ 의 적분이 실제 구현에서 왜 **두 가지** 표준 (PASCAL VOC 11-point vs COCO all-point) 이 있는가?
- COCO 의 $\text{mAP@[.5:.95]}$ 가 왜 multi-IoU 평균이고, 이것이 PASCAL VOC 의 mAP@.5 보다 엄격한 이유는?
- $\text{AP}_S, \text{AP}_M, \text{AP}_L$ 의 면적 기준 (32², 96² px) 이 어떤 통계적 동기를 갖는가?
- pycocotools 의 정확한 알고리즘 — 왜 단순 trapezoidal 적분이 아니라 monotonic interpolation 인가?

## 🔍 왜 mAP 의 정확한 정의가 중요한가

mAP 는 detection 의 표준 metric 이지만 "정확히 어떻게 계산되는가" 는 자주 모호하다. PASCAL VOC 와 COCO 의 차이를 모르면 다른 paper 의 숫자를 비교할 수 없고, custom dataset 평가에서도 잘못된 결론을 낸다. 또한 **mAP 가 PR curve 의 면적** 이라는 점이 confidence calibration · NMS · matching threshold 의 영향을 어떻게 받는지 결정한다.

## 📐 수학적 선행 조건

- **Precision** $= \text{TP}/(\text{TP} + \text{FP})$, **Recall** $= \text{TP}/(\text{TP} + \text{FN})$
- **PR curve**: confidence threshold 변화에 따른 (recall, precision) 점들
- **Riemann / trapezoidal integration**
- **Step function 의 Lebesgue integral**
- IoU (Ch1-02), TP/FP 매칭 (Ch1-01)

## 📖 직관적 이해

```
Precision-Recall Curve (single class):

  precision
   ┃
1.0┃●●●●○
   ┃    ○○
   ┃     ○○
0.5┃      ○○○
   ┃         ○○○
   ┃            ○○○
0.0┃               ○○○○○
   ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ recall
   0.0       0.5        1.0

confidence threshold 가 높음 → 적은 prediction → high precision, low recall
confidence threshold 가 낮음 → 많은 prediction → low precision, high recall

AP = curve 아래 면적 (가능하면 monotone-decreasing 으로 보정 후)

11-point (VOC):  recall ∈ {0, 0.1, ..., 1.0} 11 점에서 max precision 평균
all-point (COCO): 모든 recall 점의 ladder integral (np.trapz 와 비슷)
```

**비유**: precision–recall 은 시험 응시자가 답안을 confidence 순으로 적었을 때, 위에서 k개 만 보면 "정답률 (precision)" 과 "전체 정답 중 몇 개 맞췄나 (recall)" 의 trade-off 를 그린 것. 그 curve 아래 면적이 AP.

## ✏️ 엄밀한 정의

### 정의 3.1: Precision-Recall Curve

confidence threshold $\theta \in [0, 1]$ 를 변화시킬 때:
- $\text{TP}(\theta)$: $\hat s \geq \theta$ 인 prediction 중 TP 수
- $\text{FP}(\theta)$: $\hat s \geq \theta$ 인 prediction 중 FP 수
- $\text{FN}(\theta)$: 매칭 안 된 GT 수

$$P(\theta) = \frac{\text{TP}(\theta)}{\text{TP}(\theta) + \text{FP}(\theta)}, \quad R(\theta) = \frac{\text{TP}(\theta)}{\text{TP}(\theta) + \text{FN}(\theta)} = \frac{\text{TP}(\theta)}{N_{\text{GT}}}$$

PR curve $:= \{(R(\theta), P(\theta)) : \theta \in [0, 1]\}$.

### 정의 3.2: Average Precision (theoretical)

$$\text{AP} := \int_0^1 p(r) \, dr$$

여기서 $p(r) = \max\{P(\theta) : R(\theta) \geq r\}$ 는 envelope (right-monotone interpolation).

### 정의 3.3: 11-Point Interpolation (PASCAL VOC 2007)

$$\text{AP}_{\text{VOC07}} := \frac{1}{11} \sum_{r \in \{0, 0.1, \ldots, 1.0\}} p_{\text{interp}}(r)$$

$p_{\text{interp}}(r) := \max_{\tilde r \geq r} P(\tilde r)$.

### 정의 3.4: All-Point Integration (COCO, VOC2010+)

PR curve 를 recall 점들의 step function 으로 보고:
$$\text{AP}_{\text{all}} := \sum_{i=1}^{n} (R_i - R_{i-1}) \cdot p_{\text{interp}}(R_i), \quad R_0 = 0$$

여기서 prediction 을 confidence desc 로 정렬했을 때 $R_i$ 는 $i$-번째 prediction 까지의 recall.

### 정의 3.5: COCO mAP@[.5:.95] 와 size-stratified AP

10 IoU threshold $\mathcal{T} = \{0.50, 0.55, \ldots, 0.95\}$ 와 $C$ class 에 대해:
$$\text{mAP}_{\text{COCO}} := \frac{1}{|\mathcal{T}|} \frac{1}{C} \sum_{\tau \in \mathcal{T}} \sum_{c=1}^C \text{AP}_c(\tau)$$

크기 stratification:
- $\text{AP}_S$: GT area $< 32^2$ px
- $\text{AP}_M$: $32^2 \leq$ area $< 96^2$
- $\text{AP}_L$: area $\geq 96^2$

## 🔬 정리와 증명

### 정리 3.1: PR Curve 의 monotonicity (없음) 와 envelope 의 필요성

**관찰**: detector 의 raw PR curve 는 일반적으로 monotone-decreasing 이 아니다 — recall 이 증가할 때 precision 이 잠깐 올라갈 수 있다 (FP 후 TP 가 연속해서 발생).

**증명**: 정렬된 prediction sequence 에서 $i$-th 가 FP 이면 $R$ 변화 없고 $P$ 감소, $i+1$-th 가 TP 이면 $R, P$ 모두 증가 (분자만 증가). 따라서 zigzag 가능. $\square$

> 💡 **함의**: AP 의 정의는 envelope $p(r)$ 를 사용 — "어떤 recall $r$ 까지 가서 precision 의 best 를 가져온다" 는 의미. 이렇게 monotone 으로 보정한 후 적분.

### 정리 3.2: 11-point AP 와 All-point AP 의 차이

**명제**: 같은 PR curve 에 대해 일반적으로 $\text{AP}_{\text{VOC07}} \neq \text{AP}_{\text{all}}$ 이다.

**증명**: 11-point 는 11 개의 sample 의 평균 — 양자화 오차 존재. PR curve 가 매우 step-like 이면 11-point 가 $\text{AP}_{\text{all}}$ 보다 systematically 높거나 낮을 수 있다. 예: 10 GT, 10 TP 가 모두 confidence 1.0 이면 PR curve 는 (0, 1) → (1, 1) 의 직선. 11-point = 1.0, all-point = 1.0 (이 경우 일치). 그러나 detector 가 부정확하면 차이 발생. $\square$

> 💡 **결론**: PASCAL VOC2010+ 와 COCO 는 모두 all-point 사용. 옛 논문 (VOC07) 만 11-point. 비교 시 metric 일치 필수.

### 정리 3.3: COCO mAP@[.5:.95] 가 mAP@.5 보다 strictly tighter upper bound 가 아니다

**명제**: 두 metric 은 서로 다른 정보를 측정 — mAP@.5 는 "느슨한 box quality" 평균, mAP@[.5:.95] 는 "엄격한 box quality" 평균. 한 모델이 mAP@.5 는 높고 mAP@.5:.95 는 낮을 수 있음.

**증명 (예시)**: detector A 가 모든 GT 에 대해 IoU = 0.6 의 prediction → mAP@.5 = 1.0, mAP@.75 = 0, mAP@.95 = 0. detector B 가 모든 GT 에 대해 IoU = 0.92 → mAP@.5 = 1.0, mAP@.9 = 1.0, mAP@.95 = 0. mAP@.5 동률, mAP@[.5:.95] B 가 우위. $\square$

> 💡 **함의**: COCO 가 single number 로 model 을 비교하려면 mAP@[.5:.95] 가 더 informative.

## 💻 NumPy / PyTorch 구현 검증

### 실험 1: PR Curve 그리기

```python
import torch, numpy as np, matplotlib.pyplot as plt

def pr_curve(scores, labels, n_gt):
    """
    scores: (N,) confidence
    labels: (N,) 1=TP, 0=FP
    n_gt:   total GT count
    """
    order = scores.argsort(descending=True)
    labels = labels[order]
    tp = (labels == 1).cumsum(0).float()
    fp = (labels == 0).cumsum(0).float()
    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / max(n_gt, 1)
    return recall.numpy(), precision.numpy()

# 가짜 detection
scores = torch.tensor([0.95, 0.9, 0.85, 0.7, 0.6, 0.5, 0.4])
labels = torch.tensor([1,    1,   0,    1,   0,   1,   0])
n_gt = 5
r, p = pr_curve(scores, labels, n_gt)
plt.step(r, p, where='post'); plt.xlabel('Recall'); plt.ylabel('Precision')
```

### 실험 2: 11-point vs All-point AP

```python
def ap_11point(recall, precision):
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        prec_at_r = precision[recall >= r].max() if (recall >= r).any() else 0
        ap += prec_at_r / 11
    return ap

def ap_allpoint(recall, precision):
    """COCO style — envelope 적용 후 step integral"""
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    # envelope: 우측에서 좌측으로 max
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

print(f"AP (11pt) = {ap_11point(r, p):.4f}")
print(f"AP (all)  = {ap_allpoint(r, p):.4f}")
```

### 실험 3: COCO multi-IoU 평균

```python
def map_coco(predictions_per_thresh, n_gt):
    """
    predictions_per_thresh: dict of iou_thresh -> (scores, labels)
    """
    aps = []
    for iou in np.arange(0.5, 1.0, 0.05):
        scores, labels = predictions_per_thresh[round(iou, 2)]
        r, p = pr_curve(torch.tensor(scores), torch.tensor(labels), n_gt)
        aps.append(ap_allpoint(r, p))
    return float(np.mean(aps))

# COCO 처럼 IoU 별로 매칭이 다름을 흉내 (실제론 box matching 이 다르게 이뤄짐)
```

### 실험 4: pycocotools 와의 sanity 비교

```python
# 실험적으로 pycocotools 와 같은 결과를 확인하려면:
# from pycocotools.coco import COCO
# from pycocotools.cocoeval import COCOeval
# coco_gt = COCO('annotations.json')
# coco_dt = coco_gt.loadRes('predictions.json')
# E = COCOeval(coco_gt, coco_dt, iouType='bbox')
# E.evaluate(); E.accumulate(); E.summarize()
# E.stats[0] = mAP@[.5:.95], E.stats[1] = mAP@.5, E.stats[2] = mAP@.75
# E.stats[3:6] = AP_S/M/L
```

## 🔗 실전 활용

- **COCO leaderboard**: 항상 mAP@[.5:.95] 단일 숫자로 ranking
- **Open Images**: mAP@.5 + class hierarchy 고려한 변형
- **LVIS**: AP_r / AP_c / AP_f (rare/common/frequent) 별도 — long-tail (Ch6-02)
- **Industry use**: real-time detector 는 보통 mAP@.5 + FPS 으로 성능표를 작성
- **Custom dataset**: pycocotools 호환 JSON 으로 변환하면 표준 metric 자동

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **GT 당 한 번만 매칭** | 매칭 알고리즘 가정 | crowded scene 에서 올바른 매칭 어려움 |
| **Class disjoint** | multi-label 시 별도 평가 | OWL-ViT 등 open-vocabulary 시 별도 |
| **Confidence calibration** | $\hat s$ 가 신뢰도와 비례한다 가정 | uncalibrated → curve 모양 왜곡 |
| **Box-only metric** | mask AP 는 별도 정의 | Mask R-CNN · SAM 평가 시 별도 |

## 📌 핵심 정리

$$\boxed{\text{AP} = \int_0^1 p_{\text{interp}}(r) \, dr, \quad p_{\text{interp}}(r) = \max_{\tilde r \geq r} P(\tilde r)}$$

$$\boxed{\text{mAP}_{\text{COCO}} = \frac{1}{|\mathcal{T}|} \frac{1}{C} \sum_{\tau, c} \text{AP}_c(\tau), \quad \mathcal{T} = \{.5, .55, \ldots, .95\}}$$

| 변형 | 정의 | 사용처 |
|------|------|--------|
| **AP@.5** | IoU≥0.5 에서 envelope 적분 | PASCAL VOC, 빠른 평가 |
| **AP@.75** | "stricter" | COCO secondary |
| **mAP@[.5:.95]** | 10 IoU 평균 | COCO primary |
| **AP_S/M/L** | size-stratified | 작은 객체 성능 진단 |

## 🤔 생각해볼 문제

### 문제 1 (기초): 11-point AP 손 계산

PR curve 가 (0, 1.0), (0.2, 0.8), (0.4, 0.7), (0.6, 0.5), (0.8, 0.3), (1.0, 0.0) 일 때 11-point AP 를 계산하시오.

<details>
<summary>해설</summary>

각 sample 점 $r \in \{0, 0.1, \ldots, 1.0\}$ 에서 $p_{\text{interp}}(r) = \max\{P(\tilde r) : \tilde r \geq r\}$ 를 계산한다. 주어진 PR 점들 $\{(0, 1.0), (0.2, 0.8), (0.4, 0.7), (0.6, 0.5), (0.8, 0.3), (1.0, 0.0)\}$ 만 보면 충분.

| $r$   | $\tilde r \geq r$ 인 점들의 $P$            | $p_{\text{interp}}$ |
|-------|---------------------------------------------|--------------------|
| 0.0   | 1.0, 0.8, 0.7, 0.5, 0.3, 0.0                | 1.0                |
| 0.1   | 0.8, 0.7, 0.5, 0.3, 0.0                     | 0.8                |
| 0.2   | 0.8, 0.7, 0.5, 0.3, 0.0                     | 0.8                |
| 0.3   | 0.7, 0.5, 0.3, 0.0                          | 0.7                |
| 0.4   | 0.7, 0.5, 0.3, 0.0                          | 0.7                |
| 0.5   | 0.5, 0.3, 0.0                               | 0.5                |
| 0.6   | 0.5, 0.3, 0.0                               | 0.5                |
| 0.7   | 0.3, 0.0                                    | 0.3                |
| 0.8   | 0.3, 0.0                                    | 0.3                |
| 0.9   | 0.0                                         | 0.0                |
| 1.0   | 0.0                                         | 0.0                |

합 = $1.0 + 0.8 + 0.8 + 0.7 + 0.7 + 0.5 + 0.5 + 0.3 + 0.3 + 0 + 0 = 5.6$.

$\text{AP}_{\text{VOC07}} = 5.6 / 11 \approx 0.509$.

</details>

### 문제 2 (심화): mAP@.5 와 mAP@[.5:.95] 의 차이가 큰 detector 의 특성

mAP@.5 = 0.7 인데 mAP@[.5:.95] = 0.3 인 모델은 어떤 특성을 가지는가?

<details>
<summary>해설</summary>

GT 와 IoU 0.5–0.7 정도의 "느슨한" 매칭은 잘 맞추지만, IoU > 0.85 의 "정확한" 매칭이 거의 없는 상태. 즉 **box localization 이 부정확** — class 는 잘 맞추지만 box 가 살짝 어긋남.

원인 가능성: (1) feature map 해상도 부족 (FPN 부재, 작은 stride), (2) IoU loss 미사용, (3) anchor 가 너무 coarse, (4) NMS threshold 로 좋은 후보 제거.

해결: GIoU/CIoU loss 도입, finer pyramid level, smaller anchor, NMS threshold 조정.

</details>

### 문제 3 (논문 비평): mAP 의 한계와 대안

mAP 가 detection 평가의 표준이지만 비판이 있다 — (a) confidence calibration 무관, (b) localization 과 classification 동시 평가, (c) crowded scene 에서 의도와 다름. 대안 metric (LRP, OptimalScore, JaccardIdx) 의 motivating idea 를 분석하시오.

<details>
<summary>해설</summary>

**LRP (Localization-Recall-Precision, Oksuz 2018)**: $\text{LRP} = \alpha \cdot \text{Loc error} + \beta \cdot (1 - \text{Recall}) + \gamma \cdot (1 - \text{Precision})$. 세 component 를 명시적으로 분리. 단점: 새로운 hyperparameter, 채택률 낮음.

**Mean Optimal Score / Calibration metrics**: confidence 의 calibration error 를 별도 평가 — modern detector 의 over/under-confidence 문제 노출.

**Jaccard Index (panoptic quality, PQ)**: panoptic segmentation 에서 사용 — TP 의 IoU 를 직접 평균. crowded scene 에서 mAP 보다 robust.

**결론**: mAP 가 통일적이라 standard 로 자리잡았지만, downstream task (autonomous driving, surveillance) 에 따라 별도 평가가 필요할 수 있다.

</details>

---

<div align="center">

[◀ 이전](./02-iou-and-box-loss.md) | [📚 README](../README.md) | [다음 ▶](./04-nms.md)

</div>
