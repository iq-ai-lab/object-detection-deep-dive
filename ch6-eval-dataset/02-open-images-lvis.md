# 02. Open Images, LVIS, OpenVocabulary

## 🎯 핵심 질문

- LVIS 의 1203 class 의 long-tail distribution 이 COCO 의 80 class 와 어떻게 다른가? rare/common/frequent 의 정확한 정의는?
- Long-tail 학습의 두 main 전략 — re-sampling vs federated loss — 의 수학적 차이?
- Open Images V7 의 hierarchical taxonomy 가 detection metric 에 어떻게 영향을 주는가?
- Objects365, V3Det 의 large-scale dataset 이 COCO 와 함께 쓰이는 정당성?
- 각 dataset 이 노출하는 modeling problem 의 차이 — class imbalance, taxonomy, scale 등?

## 🔍 왜 COCO 만으로는 부족한가

COCO 의 80 class 는 detection 의 standard 지만, real-world 의 vocabulary 와 큰 격차. 1000+ class 의 detector 가 production 에 필요. LVIS 는 long-tail 의 modeling problem 을 명시적으로 노출, Open Images 는 hierarchical taxonomy + larger scale, Objects365 는 large-scale + diverse. 각 dataset 이 다른 modeling challenge 를 부각하며, 함께 사용 시 detection model 의 robustness 와 generality 평가.

## 📐 수학적 선행 조건

- **Class imbalance** (Ch3-04 Focal Loss)
- **Long-tail distribution**: power-law 분포
- **Hierarchical classification**: parent-child class
- **Federated learning** 의 일반 idea (LVIS 의 federated annotation)

## 📖 직관적 이해

```
LVIS 의 Long-Tail Distribution:

  Class index (sorted by frequency):
    
    log(count)
       ┃
   100k┃●
       ┃ ●●
    10k┃   ●●●
       ┃      ●●●●
     1k┃          ●●●●●
       ┃              ●●●●●●
    100┃                   ●●●●●●●●●
       ┃                            ●●●●●●●●●●●●
     10┃                                      ●●●●●●●●●●●●●●●● ← rare
       ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ class index
       1                                                      1203
    
    Frequent (f): >100 image
    Common (c): 10-100 image
    Rare (r): <10 image
    
    AP_r 가 보통 AP_f 의 1/3 — extreme imbalance

Open Images V7 의 Hierarchical Taxonomy:

  /m/01yrx (Cat)
    └─ Mammal
        └─ Animal
            └─ Living thing
                └─ Entity (root)
  
  /m/0c9ph5 (Carnivore)
    └─ Mammal
        ...
  
  Detection 시: child class 가 parent 도 implicit 매칭
  e.g., "Cat" 으로 detect → "Mammal", "Animal" 도 partial credit
  
  Hierarchical mAP: parent 매칭의 partial weight

Federated Annotation (LVIS):

  COCO: 모든 image 의 모든 class 에 대해 annotation (exhaustive)
  LVIS: image 별로 일부 class 만 annotated (federated)
    - "이 image 에 cat 있나?" 를 일부 class 에만 묻기
    - Annotation cost ↓
    - 그러나 unannotated = "확실히 없음" 이 아님

  Federated Loss:
    annotated class 의 prediction 만 backprop
    unannotated class 는 무시
```

**비유**: COCO 가 "수능 80 과목" 이라면, LVIS 는 "백과사전 1203 분야 — 각 분야의 깊이가 다름". Open Images 는 "도서관 분류 (계층적 taxonomy)". 각 dataset 의 evaluation 도 그 구조 반영.

## ✏️ 엄밀한 정의

### 정의 LVIS.1: LVIS Dataset (Gupta 2019)

- 100k images (subset of COCO + extra)
- **1203 categories** (vs COCO 80)
- ~2M instance segmentation mask
- Long-tail: top 100 class 가 80% sample 차지

### 정의 LVIS.2: Frequency-Based Categories

| Tier | 정의 | 비율 |
|------|------|------|
| **Frequent (f)** | $\geq 100$ training images | ~30% |
| **Common (c)** | $10 \leq \cdot < 100$ | ~30% |
| **Rare (r)** | $1 \leq \cdot < 10$ | ~40% |

### 정의 LVIS.3: AP_r, AP_c, AP_f, AP

- $\text{AP}_r$: rare class 의 평균 AP
- $\text{AP}_c$: common
- $\text{AP}_f$: frequent
- $\text{AP}$: 모든 class 의 평균 (LVIS 의 main metric)

전형적: AP_r 5–15, AP_c 20–30, AP_f 30–40 → AP 20–25.

### 정의 LVIS.4: Federated Loss

각 image 의 annotated class set $\mathcal{N}(i) \subseteq \mathcal{C}$:
$$L = \sum_i \sum_{c \in \mathcal{N}(i)} L_{\text{cls}}(p_{ic}, y_{ic})$$

unannotated class $\mathcal{C} \setminus \mathcal{N}(i)$ 는 loss 에 기여 없음 — "we don't know" 처리.

### 정의 OI.1: Open Images V7

- **600 leaf categories** (계층 포함 시 ~7000)
- **1.7M images**
- **~14M box annotation**
- **~3M instance segmentation**
- Hierarchical taxonomy (WordNet 기반)

### 정의 OI.2: Hierarchical Box Recall

GT class $c$, prediction class $\hat c$ 의 hierarchical match:
- Exact: $\hat c = c$
- Partial: $\hat c$ 가 $c$ 의 ancestor (e.g., "Mammal" for "Cat") — partial credit

평가 protocol 별로 partial credit 부여 여부 다름.

### 정의 O365.1: Objects365 (Shao 2019)

- **365 categories**
- **1.7M images**, **30M box annotation**
- Diverse scenes (urban, indoor, outdoor)
- COCO + LVIS 의 균형: more class than COCO, less long-tail than LVIS

### 정의 V3D.1: V3Det (Wang 2024)

- **13,204 categories** (current largest)
- ImageNet-21k scale taxonomy
- Open-vocabulary research 의 benchmark

## 🔬 정리와 증명

### 정리 EV.1: Long-Tail 의 학습 어려움

**명제**: Standard cross-entropy training 에서 rare class 의 effective gradient 가 frequent class 의 1/100 미만.

**증명**: SGD batch 의 expected gradient on class $c$:
$$\mathbb{E}[g_c] \propto P(c \in \text{batch}) \cdot |\partial L / \partial w_c|$$

$P(c \in \text{batch}) \propto N_c$ (class $c$ 의 sample 수). LVIS rare class: $N_r = 5$, frequent: $N_f = 1000$. ratio $= 200$.

따라서 frequent 의 gradient 가 rare 보다 200× → frequent 가 weight 를 dominate, rare 의 학습 부족. $\square$

> 💡 **해결**: re-sampling (oversampling rare), re-weighting (loss 에 inverse-frequency weight), federated loss (negative sample 줄이기).

### 정리 EV.2: Repeat Factor Sampling 의 정당성

**명제**: LVIS paper 의 Repeat Factor Sampling — 각 image 의 repeat factor:
$$r_i = \max\left(1, \sqrt{\frac{t}{\min_{c \in \mathcal{N}(i)} f_c}}\right)$$

여기서 $f_c = N_c / N_{\text{total}}$, $t = 0.001$ (paper). rare class 가 있는 image 가 더 자주 sampled.

**증명 (효과)**:
- Frequent class only image: $r = 1$ (no repetition)
- Rare class image: $r = \sqrt{t/f_r} \approx \sqrt{0.001 / 0.0001} = 3.2$

→ rare class 의 effective frequency 3× 증가 → 학습 신호 균형. AP_r 약 +5 향상. $\square$

### 정리 EV.3: Federated Annotation 의 Cost-Effectiveness

**명제**: LVIS 의 federated annotation 은 exhaustive 보다 ~10× 적은 cost 로 비슷한 학습 신호 제공.

**증명 (정성)**:
- Exhaustive: 모든 image × 모든 class = $N_{\text{img}} \times N_{\text{class}}$ annotation 필요
- Federated: image 별 일부 class 만 annotation. annotator 부담 ~10× 감소

학습 시 federated loss 가 unannotated class 를 무시 → noisy label 회피. 결과: 같은 budget 으로 더 많은 image 또는 더 많은 class 가능. $\square$

### 정리 EV.4: Hierarchical Taxonomy 의 Trade-off

**관찰**: Open Images 의 hierarchical taxonomy:
- 장점: real-world 의 자연스러운 grouping (Mammal ⊃ Cat)
- 단점: 평가 metric 의 ambiguity (Cat 을 Mammal 로 detect 하면 partial credit?)

**해결**: 두 metric:
- **Standard mAP**: leaf-level 만 — strict
- **Hierarchical mAP**: parent 매칭 partial credit — lenient

paper 별로 다른 metric reporting → 비교 어려움. COCO 의 simplicity 가 표준화에 유리.

> 💡 **결과**: Open Images 가 COCO 만큼 표준화되지 못한 이유 — taxonomy 의 complexity.

## 💻 구현 검증

### 실험 1: LVIS Class Frequency 분포

```python
import json
import numpy as np
import matplotlib.pyplot as plt

# LVIS annotation 로드
with open('lvis_v1_train.json') as f:
    data = json.load(f)

# Class 별 image 수 (federated annotation)
class_counts = {}
for ann in data['annotations']:
    cid = ann['category_id']
    class_counts[cid] = class_counts.get(cid, 0) + 1

counts = np.array(sorted(class_counts.values(), reverse=True))
print(f"Total classes: {len(counts)}")
print(f"Top 10 classes: {counts[:10]}")
print(f"Bottom 10:      {counts[-10:]}")

# Log-scale plot
plt.semilogy(counts)
plt.xlabel('Class index (sorted)'); plt.ylabel('Count (log)')
plt.title('LVIS long-tail distribution')
# 명확한 power-law 형태
```

### 실험 2: Repeat Factor Sampling Implementation

```python
def repeat_factor_sampling(image_to_classes, class_freq, t=0.001):
    """
    image_to_classes: dict image_id → set of class ids
    class_freq: dict class_id → frequency
    """
    repeats = {}
    for img_id, classes in image_to_classes.items():
        if not classes:
            repeats[img_id] = 1
            continue
        min_freq = min(class_freq[c] for c in classes)
        r = max(1.0, (t / min_freq) ** 0.5)
        repeats[img_id] = r
    return repeats

# 가짜 데이터
img_classes = {1: {1, 2}, 2: {3}, 3: {1, 5}}
freq = {1: 0.05, 2: 0.01, 3: 0.0001, 5: 0.001}
r = repeat_factor_sampling(img_classes, freq)
print(r)  # rare class 가 있는 image 가 더 큰 r
```

### 실험 3: Federated Loss

```python
import torch
import torch.nn.functional as F

def federated_bce_loss(pred_logits, gt_labels, annotated_classes):
    """
    pred_logits: (N, C) — N anchors, C classes
    gt_labels: (N,) — true class (or -1 for background)
    annotated_classes: set of class ids that are annotated for this image
    """
    target = torch.zeros_like(pred_logits)
    for i in range(len(gt_labels)):
        if gt_labels[i] >= 0:
            target[i, gt_labels[i]] = 1.0
    # Mask out unannotated classes
    mask = torch.zeros(pred_logits.size(-1))
    for c in annotated_classes:
        mask[c] = 1
    # BCE only on annotated columns
    return (F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none')
            * mask).mean()

logits = torch.randn(10, 100)
labels = torch.tensor([3, -1, 5, -1, 3, -1, -1, 5, -1, 3])
annotated = {3, 5, 7}  # 이 image 에서 3, 5, 7 만 annotated
print(federated_bce_loss(logits, labels, annotated))
```

### 실험 4: Hierarchical Match Recall

```python
class_hierarchy = {
    "cat": ["mammal", "animal", "entity"],
    "dog": ["mammal", "animal", "entity"],
    "car": ["vehicle", "entity"],
}

def hierarchical_match(pred_class, gt_class):
    """Return: 1.0 (exact), 0.5 (parent match), 0 (no match)"""
    if pred_class == gt_class:
        return 1.0
    if pred_class in class_hierarchy.get(gt_class, []):
        return 0.5  # parent match
    if gt_class in class_hierarchy.get(pred_class, []):
        return 0.5  # GT 가 prediction 의 child (rare)
    return 0.0

print(hierarchical_match("mammal", "cat"))   # 0.5 — partial
print(hierarchical_match("cat", "cat"))      # 1.0 — exact
print(hierarchical_match("dog", "cat"))      # 0.0 — different
```

## 🔗 실전 활용

| Dataset | Best for |
|---------|----------|
| **COCO** | 80-class detection baseline, standard eval |
| **LVIS** | Long-tail, instance segmentation focus |
| **Open Images** | Large-scale, hierarchical taxonomy |
| **Objects365** | Pretrain for transfer to small datasets |
| **V3Det** | Open-vocabulary research |
| **OpenImages + COCO + LVIS** | Comprehensive evaluation |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **LVIS 의 federated annotation** | unannotated ≠ "없음" | naive evaluation 시 false positive 과다 |
| **Open Images taxonomy 복잡** | 평가 metric 표준화 어려움 | hierarchical mAP 의 다양한 변형 |
| **LVIS rare class noise** | 5 sample 이면 statistical noise | AP_r 의 variance 큼 |
| **Dataset scale** | LVIS 학습 시 COCO 의 2× 시간 | distributed training 필수 |

## 📌 핵심 정리

| Dataset | Class | Image | Annotation 특성 |
|---------|-------|-------|----------------|
| **COCO** | 80 | 118k+5k | exhaustive |
| **LVIS** | 1203 | 100k | federated, long-tail |
| **Open Images** | 600 (leaf) | 1.7M | hierarchical |
| **Objects365** | 365 | 1.7M | large-scale balanced |
| **V3Det** | 13k | — | open-vocabulary research |

$$\boxed{\text{LVIS: AP}_r, \text{AP}_c, \text{AP}_f \text{ — long-tail aware metric}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): COCO 모델을 LVIS 에 평가?

COCO 80 class 모델을 LVIS 1203 class evaluation 에 사용 시 결과는?

<details>
<summary>해설</summary>

COCO model 은 LVIS 의 80 overlapping class 만 detect 가능. 나머지 1123 class 는 0 prediction → AP 0.

LVIS AP 계산: 1203 class 평균. 80 class 만 비-zero → AP ≈ (80 / 1203) × COCO_AP ≈ 0.07 × 35 = 2.3.

실제로는 LVIS taxonomy 가 COCO 와 다른 부분 있어 더 낮음 (~1.5).

**Lesson**: LVIS 모델은 LVIS 로 학습.

</details>

### 문제 2 (심화): Repeat Factor t 의 의미

paper 의 $t = 0.001$. 너무 작으면? 너무 크면?

<details>
<summary>해설</summary>

$r = \max(1, \sqrt{t/f_c})$.

**$t$ 작음** (0.0001): rare class 의 $r$ 작음 → frequent dominate → AP_r 약함

**$t$ 큼** (0.01): rare class 의 $r$ 매우 큼 → 매번 같은 rare image 만 보게 됨 → overfit

**$t = 0.001$**: balance — rare 가 약 3–10× repeat. AP_r 적절히 향상하면서 overfit 회피.

paper 의 ablation 에서 $t \in [10^{-4}, 10^{-2}]$ 가 robust range.

</details>

### 문제 3 (논문 비평): 진짜 universal detector 가 가능한가?

LVIS, OpenImages, V3Det 의 결합으로 universal 1203+ class detector — 진짜 가능?

<details>
<summary>해설</summary>

**현재 상태**:
- LVIS 의 SOTA AP ~25–30 (frequent), AP_r ~10–15 — rare 약점 잔존
- Open-vocabulary detector (Ch6-03) 가 unseen class 에도 약간 detection 가능
- 진짜 1203 class 를 모두 잘 하는 detector 는 아직 없음

**도전**:
- Annotation cost (1203 class 모두 학습 신호 충분히 어려움)
- Model capacity vs class balance trade-off
- Real-world 의 long-tail 은 LVIS 보다 더 극심

**돌파구 (2024+)**:
- CLIP 같은 large-scale pretraining → text embedding 으로 class 표현
- GroundingDINO + SAM 의 promptable detection
- LLM-aided annotation

**전망**: closed-set 1000+ class 보다 open-vocabulary 가 main direction. Closed-set 의 saturation 은 academic, real-world 는 open-set.

</details>

---

<div align="center">

[◀ 이전](./01-coco.md) | [📚 README](../README.md) | [다음 ▶](./03-open-vocabulary.md)

</div>
