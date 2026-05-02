# 03. Panoptic Segmentation — Mask2Former (Cheng 2022)

## 🎯 핵심 질문

- "Panoptic" = "Pan (모든) + Optic (보이는 것)" — stuff (하늘, 도로) + things (자동차, 사람) 의 통합 segmentation 의 의의는?
- 기존 instance segmentation (Mask R-CNN) + semantic segmentation (DeepLab) 의 두 모델을 하나로 통합하는 unified mask classification 의 정확한 의미는?
- Mask2Former 의 **masked attention** — mask 의 valid region 안에서만 attention — 이 어떻게 efficient 하면서 정확한가?
- Query-based mask prediction 이 detection-then-mask (Mask R-CNN, Ch2-05) 보다 어떤 advantage 를 가지는가?
- PQ (Panoptic Quality) metric 이 instance + semantic 을 어떻게 통합 평가하는가?

## 🔍 왜 Mask2Former 가 Universal Segmentation 의 표준이 되었는가

Detection · instance segmentation · semantic segmentation · panoptic segmentation 이 separate task 로 다뤄졌지만, Mask2Former 는 **하나의 architecture 로 모두 처리** — query 가 mask 를 예측, classification 이 별도. DETR 의 set prediction idea 를 segmentation 에 일반화. 단일 model 이 모든 segmentation task 의 SOTA. 2022 부터 modern segmentation 의 backbone 으로 자리잡음.

## 📐 수학적 선행 조건

- **Instance segmentation** (Ch2-05 Mask R-CNN)
- **DETR** (Ch5-01)
- **Hungarian matching** (Ch5-02)
- **Panoptic Quality (PQ)**: Kirillov 2019 의 통합 metric

## 📖 직관적 이해

```
Three Segmentation Tasks:

  Image:
  ┌────────────────────────────────────┐
  │ ☁ ☁ ☁  sky (stuff)     ☁ ☁ ☁     │
  │                                     │
  │      🚗(c1)        🚗(c2)          │
  │      car           car             │
  │                                     │
  │ road road road road road           │
  │ stuff               stuff           │
  └────────────────────────────────────┘

  Semantic Seg:  픽셀 → class only
    sky · car · car · road  (인스턴스 구분 X)

  Instance Seg:  픽셀 → (class, instance_id) for things
    car_1 · car_2  (sky/road 등 stuff 무시)

  Panoptic Seg:  모든 픽셀 → (class, instance_id)
    sky · car_1 · car_2 · road  (stuff + things 통합)

Mask2Former — Unified Mask Classification:

  Image
    ↓
  Backbone (Swin / ResNet)
    ↓
  Pixel decoder (FPN-like) → multi-scale pixel feature
    ↓
  Transformer decoder + N learnable queries (e.g., N=100)
    ↓
  각 query → (class, mask)
  
  Mask classification:
    - Each query 가 image-level binary mask 출력
    - + class prediction
    - Ranking + post-processing 으로 panoptic / instance / semantic

Masked Attention — Mask2Former 의 핵심 idea:

  표준 cross-attention: query 가 모든 image position 에 attend
  
  Masked attention: query 가 자신의 prediction mask 안에서만 attend
  
    Iter 1: 초기 broad mask
            attention 도 broad
    
    Iter 2: refined mask
            attention 도 좁아짐 → mask 안만
    
    Iter 3: tight mask
            attention 정확히 object 영역만
  
  → 학습 빠름 + accurate

Panoptic Quality (PQ):

  PQ = (Σ_match IoU) / (|TP| + |FP|/2 + |FN|/2)
       └─────────────┘   └──────────────────────┘
        SQ (segmentation     RQ (recognition
            quality)              quality)
  
  PQ = SQ × RQ
  
  TP: GT 와 매칭된 prediction (IoU > 0.5)
  FP: 매칭 안 된 prediction
  FN: 매칭 안 된 GT
```

**비유**: 사진의 모든 픽셀에 "라벨" 붙이기 — 객체 (자동차) 는 "자동차_1", "자동차_2" 처럼 인스턴스 구분, 배경 (하늘, 도로) 은 그냥 "하늘", "도로". Mask R-CNN 처럼 box 먼저가 아니라, query 100 개가 동시에 "이것은 자동차_1 의 mask" 식으로 예측.

## ✏️ 엄밀한 정의

### 정의 PS.1: Panoptic Segmentation Output

각 픽셀에 (class, instance_id) 라벨:
$$L : \mathcal{I} \to \mathcal{C} \times \mathbb{Z}$$

- **Things**: 셀 수 있는 object (car, person, bike) — instance_id $\geq 1$
- **Stuff**: amorphous 배경 (sky, road, grass) — instance_id = 0 (또는 single ID per class)

### 정의 PS.2: Mask2Former Architecture

1. **Backbone**: ResNet, Swin, ConvNeXt
2. **Pixel decoder**: deformable attention 기반 FPN — multi-scale pixel feature $\{F_l\}$
3. **Transformer decoder**: $N = 100$ learnable queries, 9 layers
4. **Output heads**:
   - Class: $\hat c_q \in \Delta^{C+1}$ (no-object 포함)
   - Mask: $\hat m_q = \sigma(q \cdot F_{\text{high-res}}) \in [0, 1]^{H \times W}$

### 정의 PS.3: Masked Attention

decoder 의 cross-attention 에서 query $q_i$ 가 자신의 prediction mask $m_i^{l-1}$ (이전 layer) 의 region 안에서만 attend:
$$\text{Attn}(q, K, V) \cdot \text{mask}, \quad \text{mask}_{ij} = \begin{cases} 1 & m_i(j) > 0.5 \\ -\infty & \text{otherwise} \end{cases}$$

이로써 decoder layer 가 점진 mask refinement.

### 정의 PS.4: Hungarian Matching + Mask-aware Cost

DETR 의 Hungarian (Ch5-02) extension:
$$L_{\text{match}} = \lambda_{\text{cls}}(-\hat p) + \lambda_{\text{ce}} L_{\text{CE}}(\hat m, m^*) + \lambda_{\text{dice}} L_{\text{Dice}}(\hat m, m^*)$$

mask-level cost 추가 — DETR 의 box L1 + GIoU 와 유사.

### 정의 PS.5: Panoptic Quality (PQ)

predictions $\{p_i\}$ 와 GT $\{g_j\}$ 의 매칭 (IoU > 0.5):
- TP: matched pair
- FP: unmatched prediction
- FN: unmatched GT

$$\text{PQ} = \underbrace{\frac{\sum_{(p, g) \in \text{TP}} \text{IoU}(p, g)}{|\text{TP}|}}_{\text{SQ}} \cdot \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}}_{\text{RQ}}$$

per-class PQ 계산 후 평균.

### 정의 PS.6: Inference for Different Tasks

같은 model output 으로:
- **Semantic**: 각 pixel 의 class 가 가장 많이 매칭된 query 의 class
- **Instance** (things only): score-ranked query, NMS 비슷 처리
- **Panoptic**: things + stuff 모두

## 🔬 정리와 증명

### 정리 PS.1: Mask Classification = Box Classification 의 일반화

**명제**: Mask2Former 의 mask classification 이 DETR 의 box classification 의 자연스러운 일반화.

**증명 (정성)**:
- DETR: 각 query → (class, box) — box 는 4-d
- Mask2Former: 각 query → (class, mask) — mask 는 image-level

box 가 axis-aligned rectangle 이라는 형태 제약을 푼 것이 mask. DETR 의 set prediction loss 가 mask 에 직접 transfer. $\square$

> 💡 **함의**: detection 의 진화 (DETR → Mask2Former) 가 segmentation 으로 자연스럽게.

### 정리 PS.2: Masked Attention 의 학습 가속

**명제**: masked attention 이 standard cross-attention 보다 빠른 수렴.

**증명**: standard cross-attention 은 모든 image position 에 attention spread → DETR-like slow convergence. Masked attention 은 mask 안만 — query 의 attention 이 처음부터 specific region 에 집중 → 학습 빠름.

paper: 100k iteration 으로 SOTA (DETR 의 500k 대비 5×). $\square$

> 💡 **결과**: DETR convergence 의 mask-specific 해결책. small object segmentation 에 특히 도움.

### 정리 PS.3: Unified Architecture 가 Specialized 보다 우위

**관찰**: ADE20k semantic segmentation:
- DeepLab v3+ (specialized): mIoU 49.0
- Mask2Former (unified): mIoU 56.1

COCO panoptic:
- Panoptic FPN (specialized): PQ 41.5
- Mask2Former: PQ 51.9

**원인**:
- Set prediction loss 가 instance / stuff 통합 처리
- Query 의 specialization 이 자동 (학습 도중 things vs stuff 자연 분담)
- Multi-task synergy (semantic + instance 학습이 panoptic 향상)

> 💡 **함의**: "한 모델로 모든 task" 가 trade-off 없이 가능 — 아키텍처 통합의 가치.

### 정리 PS.4: PQ Metric 의 분해

**명제**: PQ = SQ × RQ — segmentation quality 와 recognition quality 의 product.

**증명**: 정의 PS.5 의 분해. SQ 는 매칭된 pair 의 평균 IoU (mask quality). RQ 는 F1 score-like (detection accuracy). 둘 다 [0, 1].

PQ 가 둘 다 좋아야 — 한 쪽 약하면 전체 약함. balanced metric. $\square$

> 💡 **함의**: 단일 PQ 숫자로 model 의 detection 과 mask quality 동시 평가.

## 💻 구현 검증

### 실험 1: Mask2Former Inference

```python
# pip install transformers
from transformers import Mask2FormerProcessor, Mask2FormerForUniversalSegmentation
import torch
from PIL import Image

processor = Mask2FormerProcessor.from_pretrained(
    "facebook/mask2former-swin-large-coco-panoptic")
model = Mask2FormerForUniversalSegmentation.from_pretrained(
    "facebook/mask2former-swin-large-coco-panoptic")

img = Image.open('street.jpg')
inputs = processor(images=img, return_tensors='pt')
with torch.no_grad():
    outputs = model(**inputs)

# Panoptic post-processing
result = processor.post_process_panoptic_segmentation(
    outputs, target_sizes=[img.size[::-1]])[0]

print(f"Segmentation map: {result['segmentation'].shape}")
print(f"Segments info: {len(result['segments_info'])}")
for seg in result['segments_info'][:5]:
    print(f"  ID {seg['id']}: class {seg['label_id']}, score {seg['score']:.3f}")
```

### 실험 2: Masked Attention Skeleton

```python
import torch.nn as nn
import torch.nn.functional as F

class MaskedCrossAttention(nn.Module):
    def __init__(self, d=256, n_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
    def forward(self, query, key, value, prev_mask):
        """
        query: (B, N, d)
        key, value: (B, HW, d)
        prev_mask: (B, N, H, W) — 이전 layer 의 prediction mask
        """
        # Threshold mask 를 attention mask 로
        m_thresh = (prev_mask.flatten(2) > 0.5).float()  # (B, N, HW)
        # attention mask: -inf for excluded
        attn_mask = (1 - m_thresh).bool()  # True = exclude
        # PyTorch 의 attention mask 는 broadcasting 가능
        # 단순화: head 차원 무시
        out, _ = self.attn(query, key, value, attn_mask=attn_mask)
        return out
```

### 실험 3: PQ 계산

```python
def panoptic_quality(pred_masks, pred_classes, gt_masks, gt_classes,
                    iou_thresh=0.5):
    """
    pred_masks: (N_pred, H, W) binary
    gt_masks:   (N_gt, H, W)
    pred/gt_classes: (N,)
    """
    matched_pred, matched_gt = set(), set()
    sum_iou = 0.0
    
    for i, gt_m in enumerate(gt_masks):
        best_iou, best_j = 0, -1
        for j, pred_m in enumerate(pred_masks):
            if j in matched_pred: continue
            if pred_classes[j] != gt_classes[i]: continue
            inter = (pred_m & gt_m).sum().float()
            union = (pred_m | gt_m).sum().float()
            iou = inter / union if union > 0 else 0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou > iou_thresh:
            matched_pred.add(best_j)
            matched_gt.add(i)
            sum_iou += best_iou
    
    TP = len(matched_pred)
    FP = len(pred_masks) - TP
    FN = len(gt_masks) - TP
    SQ = sum_iou / max(TP, 1)
    RQ = TP / max(TP + 0.5*FP + 0.5*FN, 1)
    return SQ * RQ, SQ, RQ

# Toy
import torch
preds = (torch.rand(3, 64, 64) > 0.7).bool()
gts   = (torch.rand(2, 64, 64) > 0.7).bool()
pc = torch.tensor([0, 1, 0])
gc = torch.tensor([0, 1])
pq, sq, rq = panoptic_quality(preds, pc, gts, gc)
print(f"PQ={pq:.3f}, SQ={sq:.3f}, RQ={rq:.3f}")
```

### 실험 4: Mask Loss (BCE + Dice)

```python
def mask_loss(pred_logits, target_mask):
    """
    pred_logits: (N, H, W)
    target_mask: (N, H, W) binary
    """
    # BCE
    bce = F.binary_cross_entropy_with_logits(pred_logits, target_mask.float(),
                                              reduction='mean')
    # Dice
    pred_p = torch.sigmoid(pred_logits)
    inter = (pred_p * target_mask).sum(dim=[1, 2])
    union = pred_p.sum(dim=[1, 2]) + target_mask.sum(dim=[1, 2])
    dice = 1 - (2 * inter + 1) / (union + 1)
    return bce + dice.mean()

logits = torch.randn(5, 28, 28)
target = (torch.rand(5, 28, 28) > 0.5).long()
print(mask_loss(logits, target))
```

## 🔗 실전 활용

| Task | Model |
|------|-------|
| Semantic seg | Mask2Former (or DeepLab v3+) |
| Instance seg | Mask2Former (or Mask R-CNN) |
| Panoptic seg | Mask2Former |
| Open-vocab seg | OpenSeeD, X-Decoder |
| Video seg | Mask2Former-VIS |
| Promptable seg | SAM (Ch7-04) |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **N=100 query** | 매우 crowded scene cap | 늘리면 cost 증가 |
| **High-res mask** | image resolution mask 학습 | memory 큼 |
| **Stuff vs things 처리** | 별도 stuff prior 없음 — query 가 학습 | 학습 도중 자연스럽게 분담 |
| **Boundary precision** | per-pixel BCE 한계 | PointRend / boundary loss 추가 시 향상 |
| **Open-vocab 부재 (default)** | 80 / 133 class fixed | OpenSeeD 등 변형 |

## 📌 핵심 정리

| 변형 | 핵심 |
|------|------|
| **Mask R-CNN** | detection-then-mask, RoI-based |
| **MaskFormer** | unified mask classification |
| **Mask2Former** | + masked attention |
| **OneFormer** | + task token (one model for all) |
| **SAM** | promptable, foundation |

$$\boxed{\text{PQ} = \text{SQ} \times \text{RQ}}$$

$$\boxed{\text{Mask2Former: query} \to (\hat c, \hat m) \text{ via masked cross-attention}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): Stuff vs things 의 구분 이유

왜 stuff (sky) 와 things (car) 를 분리?

<details>
<summary>해설</summary>

**Things**: countable, instance-aware (car 1, car 2 가 different).
**Stuff**: uncountable, instance-agnostic (sky 의 'instance' 의미 없음).

이 구분이 panoptic 의 핵심 — instance + semantic 의 unifying.

Mask2Former 는 query 가 자동 분담:
- 일부 query → things (instance-aware)
- 일부 query → stuff (per-class 단일 mask)

학습 도중 자연스러운 specialization.

</details>

### 문제 2 (심화): 100 query 가 충분한가?

ADE20k 의 image 당 평균 10–20 segment. 100 query 면 충분?

<details>
<summary>해설</summary>

**평균 10–20 segments**: 100 query 면 5–10× margin → 충분.

**Crowded scenes**: 일부 image (군중, 사진) 는 100+ object. 100 query 부족.

**Solution**:
- Query 수 증가 (e.g. 200) — cost 증가
- Recursive prediction (한 query 가 여러 mask)
- Hierarchical query

**Mask2Former default**: 100 — sweet spot for COCO/ADE20k. specific application 별 tuning.

</details>

### 문제 3 (논문 비평): SAM 이 Mask2Former 를 obsolete 하게 만드는가?

SAM (Ch7-04) 의 promptable segmentation 이 Mask2Former 의 자리를 대체?

<details>
<summary>해설</summary>

**SAM 의 강점**:
- Class-agnostic mask, zero-shot
- Promptable (point, box, text)
- Largest training set (SA-1B)

**Mask2Former 의 잔존 가치**:
- Class-aware (built-in classification)
- End-to-end (no prompt 필요)
- Smaller, faster (real-time)

**역할 분담 (2024)**:
- Mask2Former: closed-set, fast, end-to-end
- SAM: open-set, promptable, class-agnostic
- Hybrid: GroundingDINO + SAM = open-vocab + promptable
- Mask2Former + open-vocab variant (OpenSeeD): closed → open-vocab transition

**전망**: 점차 SAM 류의 promptable + Mask2Former 의 class-aware 결합 → next-gen unified segmentation.

</details>

---

<div align="center">

[◀ 이전](./02-3d-detection.md) | [📚 README](../README.md) | [다음 ▶](./04-sam.md)

</div>
