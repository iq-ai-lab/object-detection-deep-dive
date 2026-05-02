# 01. DETR — End-to-End Set Prediction (Carion 2020)

## 🎯 핵심 질문

- DETR 의 architectural 구성 요소: CNN backbone + Transformer encoder-decoder + $N$ object query + FFN head — 각 요소의 역할은?
- Object query 가 learnable parameter 라는 의미와, 그것이 anchor 와 어떻게 다른 prior 인가?
- Cross-attention 이 query 와 image feature 를 어떻게 연결하는가? 왜 self-attention 이 아닌 cross-attention 이 핵심인가?
- $N = 100$ 의 fixed query 수와 "no-object" class 의 도입 — set prediction 의 padding strategy 의 정당성?
- DETR 이 NMS 없이 작동하는 이유 — Hungarian matching 이 training-time 에서만 작동하는 mechanism?

## 🔍 왜 DETR 이 Detection 의 Paradigm Shift 였는가

DETR (Carion 2020) 은 detection 을 처음으로 **end-to-end set prediction** 으로 정의 — anchor design, NMS post-processing, multi-stage pipeline 모두 제거. Transformer 의 attention 메커니즘이 long-range dependency 를 자연스럽게 처리하여 large object 와 global context 에 강하다. 그러나 학습 500 epoch 의 비효율은 명확한 한계 — 이후 Deformable DETR, DINO-DETR, RT-DETR 가 이를 점진 해결하며 detection 의 새 mainstream 을 형성했다.

## 📐 수학적 선행 조건

- **Transformer encoder-decoder** (선행 Transformer 레포)
- **Self-attention vs cross-attention**: $Q, K, V$ 의 origin 차이
- **Positional encoding**: 2D sine-cosine for image
- **Set prediction**: order-invariant output
- **Hungarian matching** (Ch5-02 에서 상세)

## 📖 직관적 이해

```
DETR Architecture:

  Image (e.g., 800×1066)
    ↓
  CNN Backbone (ResNet-50, frozen BN)
    ↓
  Feature map: H/32 × W/32 × 2048
    ↓ 1×1 conv 로 reduce
  H' × W' × 256
    ↓ flatten + 2D positional encoding
  (H'·W', 256) sequence
    ↓
  ┌──────────────────────────────┐
  │  Transformer Encoder         │
  │  6 layer self-attention      │
  │  → image feature 의 global    │
  │     contextualization         │
  └──────────────────────────────┘
    ↓
  Memory M ∈ ℝ^{H'W' × 256}
    ↓
  ┌──────────────────────────────┐
  │  Transformer Decoder         │
  │  6 layer                     │
  │                              │
  │  N = 100 learnable           │
  │  object queries Q ∈ ℝ^{N×256} │
  │                              │
  │  각 layer:                   │
  │    1. Self-attention(Q, Q, Q) │
  │    2. Cross-attention(Q, M, M)│
  │    3. FFN                    │
  └──────────────────────────────┘
    ↓
  Object embeddings ∈ ℝ^{N×256}
    ↓
  ┌─── 두 head ───────┐
  │ FFN → class       │
  │ FFN → bbox        │
  └───────────────────┘
    ↓
  Output: {(class_i, box_i)}_{i=1..N}

Training:
  Hungarian matching(predictions, GTs) → 1-to-1 assignment
  Matched pair → standard cls + box loss
  Unmatched predictions → "no-object" class

Inference:
  Top-k by class confidence
  NMS 없음!
```

**비유**: DETR 의 100 개 object query 를 "100 명의 detective" 라 생각. 각 detective 가 image 전체를 둘러보며 (cross-attention) "내가 책임질 object 가 있나?" 묻는다. detective 끼리 서로 양보하도록 (self-attention) 학습되어 같은 object 에 두 명이 dispatched 되지 않는다 — 따라서 NMS 불필요.

## ✏️ 엄밀한 정의

### 정의 D.1: DETR Architecture

$$\hat Y = \text{FFN}_{\text{head}}(\text{Decoder}(\text{Encoder}(\text{CNN}(I)), Q))$$

- $\text{CNN}$: ResNet-50, frozen BN
- Image feature $f \in \mathbb{R}^{H' \times W' \times 256}$, 2D positional encoding 추가
- $\text{Encoder}$: 6 layer Transformer encoder
- Memory $M \in \mathbb{R}^{H'W' \times 256}$
- Object queries $Q \in \mathbb{R}^{N \times 256}$, learnable
- $\text{Decoder}$: 6 layer Transformer decoder
- $\text{FFN}_{\text{head}}$: shared MLP head

### 정의 D.2: Object Query

$Q \in \mathbb{R}^{N \times d}$: learnable parameters, 학습 도중 update.

각 query $q_i$ 가 image 의 specific spatial pattern + class 에 specialize:
- 일부 query 는 image 의 좌상단 small object
- 일부는 우측 large object
- 등등 — 학습 후 분석 시 spatial/class 의 specialization 관찰 가능.

### 정의 D.3: Cross-Attention 의 Q, K, V

decoder layer 의 cross-attention:
- $Q$: decoder input (object queries 의 contextualized version)
- $K$: encoder output (memory $M$)
- $V$: encoder output (memory $M$)

각 query 가 memory 의 어떤 spatial location 에 attention 할지 학습.

### 정의 D.4: DETR Output Heads

각 query embedding $h_i \in \mathbb{R}^d$:
- **Class head**: $\hat c_i = \text{Linear}_{C+1}(h_i)$ — softmax over (C class + ∅)
- **Box head**: $\hat b_i = \sigma(\text{MLP}_{4}(h_i))$ — sigmoid 로 [0, 1] normalized $(c_x, c_y, w, h)$

### 정의 D.5: Set Prediction Loss

GT $Y = \{(c_i, b_i)\}_{i=1}^{N_{\text{gt}}}$, prediction $\hat Y = \{(\hat c_j, \hat b_j)\}_{j=1}^N$, $N \geq N_{\text{gt}}$.

Hungarian matching: $\hat \sigma : \{1, \ldots, N_{\text{gt}}\} \to \{1, \ldots, N\}$ 를 cost minimize 로 결정 (Ch5-02).

총 loss:
$$L = \sum_{i=1}^{N_{\text{gt}}} [-\log \hat p_{\hat \sigma(i)}(c_i) + \mathbb{1}_{c_i \neq \emptyset} L_{\text{box}}(b_i, \hat b_{\hat \sigma(i)})]$$

unmatched prediction 은 "no-object" 로 학습.

$L_{\text{box}}$: $\lambda_{L_1} \|b - \hat b\|_1 + \lambda_{\text{iou}} (1 - \text{GIoU}(b, \hat b))$.

paper: $\lambda_{L_1} = 5, \lambda_{\text{iou}} = 2$.

## 🔬 정리와 증명

### 정리 D.1: NMS 없이 Set Prediction 이 가능한 이유

**명제**: Hungarian matching 의 1-to-1 assignment 가 학습 도중 강제하므로, 학습 후 각 GT 에 대응하는 query 가 정확히 하나로 specialize.

**증명 (정성)**: 학습 중:
- Iter $t$: matching $\hat \sigma_t$ 에서 query $j$ 가 GT $i$ 에 매칭 → $j$ 의 prediction 이 GT $i$ 로 학습
- Iter $t+1$: 다시 matching → 같은 $j$ 가 GT $i$ 에 매칭 (안정 후)
- 학습 후: query $j$ 가 GT $i$ pattern 에 specialize

다른 query $k$ 가 같은 GT $i$ 에 prediction 하면 cls / box loss 의 unmatched penalty (no-object 학습) → $k$ 는 다른 specialization 으로 이동.

따라서 학습 종료 시 동일 object 에 multiple high-confidence prediction 이 나오지 않음 → NMS 불필요. $\square$

> 💡 **함의**: Set prediction loss 자체가 architectural NMS replacement. 그러나 학습 instability (matching 변동) 가 slow convergence 의 원인 (Ch5-03).

### 정리 D.2: $N \gg N_{\text{gt}}$ 의 정당성

**명제**: $N$ 이 image 의 max GT 수보다 충분히 클 때 Hungarian matching 의 padding 이 자연.

**증명**: COCO 의 image 당 평균 GT 약 7, max ~91. $N = 100$ 이면 거의 모든 image 에서 $N \geq N_{\text{gt}}$. unmatched query 는 "no-object" 학습 → background 로 specialize.

만약 $N < N_{\text{gt}}$ 이면 일부 GT 가 매칭 안 됨 → recall 손해. paper 의 ablation: $N = 100$ 이 robust default. $\square$

> 💡 **trade-off**: $N$ 클수록 inference time 증가 (decoder cost $O(N^2)$). $N = 300$ (RT-DETR) 도 가능하지만 cost 증가.

### 정리 D.3: Cross-Attention 이 "Where + What" 의 통합

**명제**: cross-attention 의 query-key 내적이 query 에 대해 "image 의 어디를 볼지" 와 "거기 무엇이 있는지" 를 동시 학습.

**증명**: cross-attention $\text{softmax}(Q K^\top / \sqrt{d}) V$:
- $Q K^\top$: query 와 image position 별 affinity → "어디" 결정
- $V$ multiplication: 그 위치의 visual feature 추출 → "무엇" 학습

학습 도중 query 가 specific spatial-semantic pattern 에 attend — paper 의 attention map 시각화에서 각 query 의 attention region 이 image 의 특정 area 에 집중. $\square$

> 💡 **함의**: anchor 의 explicit location prior 가 attention 의 implicit pattern 으로 대체. 학습 가능한 location-aware mechanism.

### 정리 D.4: DETR 의 Large Object 우위

**관찰**: COCO val — DETR (R-50) AP_L: 61.1 vs Faster R-CNN+FPN AP_L: 53.3. 그러나 AP_S: 21.5 vs 34.0.

**원인**:
- **Cross-attention 의 global receptive field**: large object 에 자연 적합
- **CNN+FPN 의 local conv**: small object 의 spatial detail 우세
- **DETR 의 32× downsampling**: feature map 너무 coarse → small object 손해

**해결**: Deformable DETR (Ch5-04) 의 multi-scale feature 가 small object 약점 해결.

## 💻 구현 검증

### 실험 1: HuggingFace DETR Inference

```python
# pip install transformers
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image

processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

img = Image.open('cat.jpg')
inputs = processor(images=img, return_tensors='pt')
with torch.no_grad():
    outputs = model(**inputs)

# 후처리 (NMS 없이!)
target_sizes = torch.tensor([img.size[::-1]])
results = processor.post_process_object_detection(outputs, threshold=0.7,
                                                    target_sizes=target_sizes)[0]
for s, l, b in zip(results['scores'], results['labels'], results['boxes']):
    print(f"{model.config.id2label[l.item()]}: {s:.3f} at {b.tolist()}")
```

### 실험 2: Object Query 의 학습된 specialization 시각화

```python
# 학습된 DETR 의 query 별 attention 위치 분석
# 각 query 가 image 의 어느 영역에 attend 하는지 시각화

import torch.nn as nn

# Toy: 100 query, 한 image 에서 cross-attention weight
N = 100
H_feat, W_feat = 25, 33
attn_weights = torch.softmax(torch.randn(N, H_feat * W_feat), dim=-1)
attn_2d = attn_weights.reshape(N, H_feat, W_feat)

# 각 query 의 max attention 위치
max_pos = attn_2d.flatten(1).argmax(-1)
y_pos = max_pos // W_feat
x_pos = max_pos % W_feat
# 시각화 — query 별로 다른 spatial region 에 specialize
```

### 실험 3: DETR Box Decoding

```python
def detr_decode_box(box_norm, image_size):
    """box_norm: (..., 4) in [0,1] (cx, cy, w, h)
       image_size: (H, W)
    """
    cx, cy, w, h = box_norm.unbind(-1)
    H, W = image_size
    x1 = (cx - w / 2) * W
    y1 = (cy - h / 2) * H
    x2 = (cx + w / 2) * W
    y2 = (cy + h / 2) * H
    return torch.stack([x1, y1, x2, y2], dim=-1)

box_norm = torch.tensor([[0.5, 0.4, 0.3, 0.5]])
print(detr_decode_box(box_norm, (480, 640)))  # ≈ (224, 72, 416, 312)
```

### 실험 4: DETR Set Prediction Loss 손 구현

```python
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

def detr_loss(pred_logits, pred_boxes, gt_labels, gt_boxes,
              lambda_l1=5, lambda_iou=2, no_obj_weight=0.1):
    """
    pred_logits: (N, C+1) — last is no-object
    pred_boxes:  (N, 4) — cxcywh in [0,1]
    gt_labels:   (M,)
    gt_boxes:    (M, 4) — cxcywh
    """
    N = pred_logits.size(0); M = gt_labels.size(0)
    # Cost matrix for Hungarian
    p = torch.softmax(pred_logits, -1)
    cost_cls = -p[:, gt_labels]                # (N, M)
    cost_l1 = torch.cdist(pred_boxes, gt_boxes, p=1)
    # GIoU cost (간단화)
    cost_iou = -((pred_boxes[:, None] - gt_boxes[None]).abs().sum(-1) * 0)  # placeholder
    cost = cost_cls + lambda_l1 * cost_l1 + lambda_iou * cost_iou
    # Hungarian
    pred_idx, gt_idx = linear_sum_assignment(cost.detach().numpy())
    pred_idx = torch.tensor(pred_idx); gt_idx = torch.tensor(gt_idx)
    
    # Class loss (matched + no-object weighting)
    target_cls = torch.full((N,), pred_logits.size(-1) - 1)  # no-object
    target_cls[pred_idx] = gt_labels[gt_idx]
    weights = torch.ones_like(target_cls).float()
    weights[target_cls == pred_logits.size(-1) - 1] = no_obj_weight
    L_cls = F.cross_entropy(pred_logits, target_cls, weight=None) \
            * weights.mean()
    # Box loss only on matched
    L_l1 = F.l1_loss(pred_boxes[pred_idx], gt_boxes[gt_idx])
    return L_cls + lambda_l1 * L_l1

logits = torch.randn(100, 92)  # 91 class + no-obj
boxes = torch.rand(100, 4)
gt_l = torch.tensor([3, 7])
gt_b = torch.rand(2, 4)
print(f"Loss: {detr_loss(logits, boxes, gt_l, gt_b):.4f}")
```

## 🔗 실전 활용

| Variant | 핵심 |
|---------|------|
| DETR (R-50) | original, mAP 42.0, 500 epoch |
| Conditional DETR (Meng 2021) | conditional cross-attention |
| Deformable DETR (Ch5-04) | sparse attention, 50 epoch |
| DAB-DETR (Liu 2022) | anchor-like dynamic query |
| DN-DETR (Li 2022) | denoising training |
| DINO-DETR (Ch5-05) | contrastive denoising, SOTA |
| RT-DETR (Ch3-06) | real-time variant |
| Mask DETR / Mask2Former (Ch7-03) | segmentation 통합 |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **500 epoch 필요** | very slow convergence | Deformable / DINO 가 해결 |
| **AP_S 약점** | 32× downsample | multi-scale 변형 필요 |
| **Fixed N = 100 query** | crowded scene cap | 늘리면 cost 증가 |
| **Frozen BN** | training stability | small batch 에서 fine-tune 어려움 |
| **GPU 메모리 큼** | self-attention $O(N^2)$ | Deformable 가 sparse 로 해결 |

## 📌 핵심 정리

$$\boxed{\text{DETR: } \hat Y = \text{FFN}(\text{Decoder}(\text{Encoder}(\text{CNN}(I)), Q))}$$

$$\boxed{\hat \sigma = \arg\min_\sigma \sum_i L_{\text{match}}(y_i, \hat y_{\sigma(i)})}$$

| 혁신 | 의의 |
|------|------|
| **Object query** | learnable anchor — implicit prior |
| **Cross-attention** | "where + what" 통합 |
| **Set prediction loss** | NMS 의 architectural replacement |
| **End-to-end** | 모든 design hyperparameter 제거 |
| **Large object 우위** | global receptive field |

## 🤔 생각해볼 문제

### 문제 1 (기초): Object query 가 왜 anchor 가 아닌가?

DETR 의 100 query 는 anchor 100 개와 비슷해 보인다. 차이는?

<details>
<summary>해설</summary>

**Anchor**: explicit (location, size, ratio) prior — fixed.
**Object query**: learnable parameter — 학습 후 implicit (location, size, semantic) specialization.

차이:
- anchor 는 dataset-specific tuning 필요, query 는 학습이 자동
- anchor 는 grid 의 모든 location 에 spread, query 는 sparse N 개
- anchor 는 binary (matched / not), query 는 continuous specialization

기능적으로 비슷하지만 학습 dynamics 가 다름. DAB-DETR 은 query 에 anchor-like (x, y, w, h) prior 를 직접 부여 → 학습 가속.

</details>

### 문제 2 (심화): Self-attention 을 decoder 에서 빼면?

DETR decoder 의 self-attention 은 query 들 간 communication. 빼면?

<details>
<summary>해설</summary>

self-attention 제거:
- 각 query 가 independent → 같은 GT 에 multiple high-confidence prediction 가능
- 학습 후 NMS 가 다시 필요 — DETR 의 핵심 가치 손실

self-attention 의 역할:
- Query 끼리 "양보" 학습 — "내가 GT_3 잡으니 너는 다른 거 잡아"
- Set prediction 의 1-to-1 enforcement 의 architectural 보장

paper 의 ablation: self-attention 제거 시 mAP -3 정도, NMS off 시 더 큰 손실.

</details>

### 문제 3 (논문 비평): DETR 이 정말 Faster R-CNN 을 대체할 수 있는가?

DETR 이 발표될 때 "Detection의 미래" 라 평가받았지만 production 에서는 여전히 Faster R-CNN/YOLO 가 우세. 왜?

<details>
<summary>해설</summary>

**DETR 의 진정한 가치**:
- End-to-end (no NMS, no anchor)
- Set prediction 의 algorithmic 우아함
- Transformer 의 long-range modeling

**실용적 한계**:
- 500 epoch (Faster R-CNN 의 25× 길이) — 비용 큼
- Small object 약점
- Decoder 의 quadratic cost
- Production tooling 부족 (TensorRT 지원 등)

**진화**:
- Deformable DETR (50 epoch)
- DINO-DETR (가장 강력)
- RT-DETR (real-time, production)

**결론**: 2024 시점, RT-DETR 이 Faster R-CNN 을 academic SOTA 에서 대체. Production 도 점차 이동 중. 그러나 small + medium dataset 에서는 여전히 Faster R-CNN 의 well-debugged framework 가 안정.

**전망**: 5–10 년 안에 DETR 계열이 production default. Faster R-CNN 은 historical reference.

</details>

---

<div align="center">

[◀ 이전](../ch4-anchor-free/04-cornernet.md) | [📚 README](../README.md) | [다음 ▶](./02-hungarian-matching.md)

</div>
