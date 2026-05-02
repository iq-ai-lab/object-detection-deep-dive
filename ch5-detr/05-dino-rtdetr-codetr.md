# 05. DINO-DETR & RT-DETR & Co-DETR — DETR 의 SOTA 진화

## 🎯 핵심 질문

- DINO-DETR 의 **contrastive denoising training** 이 어떻게 query 의 near-GT 학습을 가속하는가?
- **Mixed query selection** — encoder 의 top-k anchor 를 query 로 초기화 + content embedding learnable — 의 motivation?
- RT-DETR 의 hybrid encoder + uncertainty-minimal query selection 이 어떻게 DETR 을 real-time 으로 만드는가?
- Co-DETR 의 **collaborative hybrid assignment** (one-to-one + one-to-many) 가 DETR 의 학습 가속의 새 axis 를 제공하는 mechanism?
- 2024 시점, COCO mAP 63+ 의 DINO-DETR 이 detection SOTA 인 이유와 그 한계?

## 🔍 왜 이 세 변형이 Modern DETR 의 결정판인가

Deformable DETR (Ch5-04) 가 50 epoch convergence 를 가능하게 한 후, 다음 challenge 는 **추가 가속 + accuracy 극대화 + production deployment**. DINO-DETR (12 epoch, COCO 63 mAP), RT-DETR (real-time), Co-DETR (학습 가속의 새 idea) 이 각각 다른 axis 의 진화를 보여준다. 이 세 paper 가 modern detection 의 SOTA 를 형성하며, 2025+ 의 detection 은 이들 위에 build 되고 있다.

## 📐 수학적 선행 조건

- **Deformable DETR** (Ch5-04)
- **Hungarian matching** (Ch5-02)
- **Contrastive learning**: positive vs negative pair
- **Hybrid one-to-one / one-to-many assignment** (Co-DETR 의 핵심)
- **Quality estimation**: cls × IoU joint score

## 📖 직관적 이해

```
DINO-DETR (Zhang 2023):

  Mixed Query Selection:
  
    Encoder feature → top-K (=900) anchor proposal
    │
    ├── Anchor 의 spatial: query 의 reference point 초기값 (학습 가능)
    │
    └── Content embedding: 항상 learnable (anchor 의 cls feature 무시)
  
  Contrastive Denoising Training:
  
    GT box 에 noise 추가:
    
      Positive query: GT + small noise (∈ box 안)
      Negative query: GT + big noise (밖)
    
    학습: query 가 positive label 로, negative 가 ∅ 로 학습
    → query 가 GT 부근에서 정확한 prediction 학습 (denoising)
    → 일반 query 의 matching instability 보완

RT-DETR (Zhao 2024):

  Hybrid Encoder:
    AIFI (single-scale efficient attention) on top level
    + CCFM (FPN-like cross-scale fusion) for lower levels
    
  Uncertainty-Minimal Query Selection:
    각 anchor 의 cls × IoU joint quality
    + spatial neighbor variance (uncertainty)
    Top-K by (quality - β · uncertainty)
    → 학습 안정 + inference 가속

Co-DETR (Zong 2023):

  One-to-one assignment (DETR 의 표준):
    각 query 가 정확히 한 GT
  
  One-to-many auxiliary heads:
    + RetinaNet-like dense head
    + Faster R-CNN-like RPN+head
  
  학습: 모든 head 의 loss 합 (auxiliary 는 dense supervision)
  Inference: one-to-one head 만 사용
  
  → 학습 신호 다층화 → 더 빠른 backbone 학습
  
  COCO mAP 64.1 (Swin-L) — 새로운 SOTA
```

**비유**: 학생 (query) 학습에서:
- DINO: "정답 옆 약간 잘못된 답" (denoising) 으로 정확도 학습
- RT-DETR: "확신있는 답" (uncertainty 적은 anchor) 만 학습
- Co-DETR: "여러 선생님" (auxiliary head) 의 supervision 동시 받음

## ✏️ 엄밀한 정의

### 정의 ME.1: Contrastive Denoising Training (CDN)

GT box $b^*$ 에 noise 추가:
- $b_{\text{pos}} = b^* + \epsilon_{\text{small}}$, $\epsilon_{\text{small}} \in (-\delta_1, \delta_1)$
- $b_{\text{neg}} = b^* + \epsilon_{\text{big}}$, $\epsilon_{\text{big}} \in (-\delta_2, -\delta_1) \cup (\delta_1, \delta_2)$

paper: $\delta_1 = 0.4$ (box size 비례), $\delta_2 = 1.2$.

이들을 query 의 **denoising group** 으로 사용 — fixed matching (positive → GT class, negative → ∅).

총 query: $N_{\text{normal}} + 2 \cdot N_{\text{denoising}}$ (positive + negative).

### 정의 ME.2: Mixed Query Selection

encoder output $E \in \mathbb{R}^{HW \times d}$. 각 location 의 anchor objectness:
$$s_i = \text{Linear}_2(e_i)$$

Top-$N_{\text{query}}$ ($= 900$ in DINO-DETR):
- **Spatial part**: 그 anchor 의 (x, y, w, h) → query 의 reference box 초기값
- **Content part**: learnable parameter (encoder feature 무시)

이로써 spatial prior 는 image-specific, content 는 dataset-specific.

### 정의 ME.3: Uncertainty-Minimal Query Selection (RT-DETR)

각 anchor $a$ 의 alignment score:
$$s_a = p_a \cdot u_a$$

- $p_a$: predicted class probability
- $u_a$: predicted IoU (또는 IoU 와 GT)

**Uncertainty**: spatial neighbor 들 사이의 $s$ 의 variance:
$$\text{Var}(s_a) = \frac{1}{|N(a)|} \sum_{b \in N(a)} (s_b - \bar s_a)^2$$

Top-$N$ by $s_a - \beta \cdot \text{Var}(s_a)$.

### 정의 ME.4: One-to-One vs One-to-Many Assignment (Co-DETR)

**One-to-one** (DETR 표준): Hungarian matching, 각 query → 1 GT.

**One-to-many** (auxiliary):
- ATSS-style: 각 GT 가 여러 anchor 와 매칭
- RetinaNet head: dense per-anchor supervision
- Faster R-CNN-style RPN+RCNN head

Co-DETR loss:
$$L = L_{\text{DETR}} + \lambda_1 L_{\text{ATSS}} + \lambda_2 L_{\text{Faster}}$$

inference: $L_{\text{DETR}}$ branch 만 사용.

### 정의 ME.5: DINO-DETR Total Architecture

1. Backbone (Swin-L 또는 ConvNeXt) → multi-scale feature
2. Deformable encoder
3. Mixed query selection: encoder → top-900 anchor
4. CDN-augmented decoder: 900 normal + 200 denoising query
5. Iterative box refinement
6. Output: top-100 by confidence

## 🔬 정리와 증명

### 정리 ME.1: CDN 이 학습 안정성을 향상

**명제**: denoising group 의 fixed matching 이 normal group 의 matching instability 를 보완.

**증명 (정성)**: denoising group: query 가 GT-noisy 이므로 직접 GT 로 학습 → fixed target. 이 학습 신호가 backbone, encoder 의 학습을 stable 하게 만듦.

normal group: instability 여전 있지만 backbone/encoder 가 이미 well-trained → matching 이 더 빨리 stable. 결과 12 epoch convergence. $\square$

> 💡 **함의**: DETR 의 instability 를 architectural change 없이 training trick 으로 해결.

### 정리 ME.2: Mixed Query Selection 의 효과

**명제**: anchor 의 spatial 만 사용, content 는 learnable 이 best.

**증명 (paper ablation)**:
- All learnable (DETR original): 50 epoch, mAP 49.0
- All anchor (spatial + content): 50 epoch, mAP 49.5 (변동)
- Mixed (spatial anchor + learnable content): 50 epoch, mAP 50.5 (+1.5)

이유: anchor 의 spatial 은 image-specific 정보 (좋은 prior), content 는 dataset-level pattern (learnable 이 더 robust). $\square$

### 정리 ME.3: RT-DETR 의 Real-Time 가능성

**명제**: AIFI + CCFM + Uncertainty Query → 53.1 AP @ 108 FPS.

**원인 분해**:
- AIFI: highest level 만 attention → encoder cost ↓
- CCFM: efficient FPN-like fusion
- Uncertainty query: 학습 안정 → fewer epoch
- DETR 의 NMS-free: deterministic latency

> 💡 **결과**: YOLO 와 동등 FPS, 대등 mAP — production 진입 가능.

### 정리 ME.4: Co-DETR 의 학습 가속의 의외성

**명제**: auxiliary one-to-many head 가 학습 신호 풍부화 → backbone 학습 빨라짐.

**증명**:
- DETR: 한 query → 한 GT, gradient 가 제한적
- Co-DETR: 추가 ATSS/RPN head 가 backbone 에 dense gradient 흘림
- 이 추가 gradient 가 backbone 의 representation 을 빠르게 학습

paper: 12 epoch DINO-DETR (50.4 mAP) → Co-DETR 12 epoch (52.1 mAP) — 같은 epoch 에서 +1.7. $\square$

> 💡 **함의**: one-to-one 의 sparsity 가 본질적 cost. one-to-many auxiliary 가 free lunch. 모든 modern DETR 변형이 채택 trend.

## 💻 구현 검증

### 실험 1: Contrastive Denoising Group 생성

```python
import torch

def add_noise_to_box(gt_box, noise_scale=0.4):
    """
    gt_box: (4,) cxcywh in [0,1]
    return: noisy box
    """
    cx, cy, w, h = gt_box.unbind(-1)
    noise = torch.randn(4) * noise_scale * torch.cat([w.unsqueeze(0), h.unsqueeze(0),
                                                       w.unsqueeze(0), h.unsqueeze(0)])
    return gt_box + noise

def cdn_groups(gt_boxes, n_dn=100):
    """
    Generate denoising query groups
    """
    pos_queries = []
    neg_queries = []
    for _ in range(n_dn):
        for gt in gt_boxes:
            pos_queries.append(add_noise_to_box(gt, 0.2))   # small noise
            neg_queries.append(add_noise_to_box(gt, 1.0))   # big noise
    return torch.stack(pos_queries), torch.stack(neg_queries)

gt = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
pos, neg = cdn_groups(gt, n_dn=5)
print(f"Pos shape: {pos.shape}")  # (5, 4)
```

### 실험 2: Mixed Query Selection

```python
def mixed_query_selection(encoder_output, n_query=300, learnable_content=True):
    """
    encoder_output: (HW, d)
    return: queries (N, d), reference_points (N, 4)
    """
    # Top-K by objectness
    objectness = encoder_output[:, 0]  # 첫 dim 을 objectness 로 사용 (placeholder)
    top_idx = objectness.argsort(descending=True)[:n_query]
    spatial = encoder_output[top_idx, 1:5]  # x, y, w, h (placeholder)
    if learnable_content:
        content = torch.nn.Parameter(torch.randn(n_query, encoder_output.size(-1)))
    else:
        content = encoder_output[top_idx]
    return content, spatial

enc = torch.randn(2400, 256)
queries, ref = mixed_query_selection(enc)
print(f"Queries: {queries.shape}, ref: {ref.shape}")
```

### 실험 3: Uncertainty Query Selection (RT-DETR)

```python
def uncertainty_query(encoder_output, beta=0.5, n_query=300):
    """
    encoder_output: (HW, d) — assume cls + IoU 헤드 출력 포함
    """
    cls_score = torch.sigmoid(encoder_output[:, 0])     # placeholder
    iou_score = torch.sigmoid(encoder_output[:, 1])
    quality = cls_score * iou_score
    # Spatial neighbor variance
    H = W = int(encoder_output.size(0) ** 0.5)
    quality_2d = quality.reshape(H, W)
    # 3×3 mean
    import torch.nn.functional as F
    pad = quality_2d.unsqueeze(0).unsqueeze(0)
    mean3x3 = F.avg_pool2d(pad, 3, stride=1, padding=1).squeeze()
    var3x3 = ((quality_2d - mean3x3)**2).flatten()
    score = quality - beta * var3x3
    top_idx = score.argsort(descending=True)[:n_query]
    return top_idx

enc = torch.randn(64*64, 256)
top = uncertainty_query(enc)
print(f"Selected query indices: {top[:5]}")
```

### 실험 4: Co-DETR Multi-Head Loss Skeleton

```python
class CoDETR(torch.nn.Module):
    def __init__(self, n_classes=80, n_query=300):
        super().__init__()
        # DETR head (one-to-one)
        self.detr_head = lambda x: (torch.randn(x.size(0), n_query, n_classes + 1),
                                     torch.rand(x.size(0), n_query, 4))
        # ATSS head (one-to-many) — auxiliary
        self.atss_head = lambda x: torch.randn(x.size(0), 1000, n_classes + 4)
        # Faster R-CNN style RPN (auxiliary)
        self.rpn_head = lambda x: torch.randn(x.size(0), 1000, 5)
    def forward(self, x):
        return {
            "detr": self.detr_head(x),
            "atss": self.atss_head(x),
            "rpn": self.rpn_head(x),
        }

# Training: 모든 head loss 합
# Inference: detr head 만 사용
```

## 🔗 실전 활용

| Variant | mAP (COCO) | Use case |
|---------|------------|----------|
| DETR (R-50) | 42.0 | educational |
| Deformable DETR (R-50) | 46.2 | baseline |
| DINO-DETR (R-50) | 50.4 (12 epoch), 51.2 (24 epoch) | 일반 SOTA |
| DINO-DETR (Swin-L) | 63.3 | leaderboard SOTA |
| RT-DETR (R-50) | 53.1 @ 108 FPS | real-time production |
| Co-DETR (Swin-L) | 64.1 | 학습 가속 + 가장 강 |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **DINO-DETR 의 query 수 = 900** | memory 큼 | small GPU 어려움 |
| **CDN 의 hyperparameter** | $\delta_1, \delta_2$ tuning | 대부분 robust default |
| **RT-DETR 의 single-scale attention** | small object 약점 잔존 | multi-scale variant 시도 중 |
| **Co-DETR 의 auxiliary head** | training cost 추가 | inference 는 cost 동일 |
| **Pretraining 의존성** | ImageNet (또는 더 큰) pretrain 필수 | scratch 학습 매우 어려움 |

## 📌 핵심 정리

| Variant | 핵심 기여 |
|---------|----------|
| **DINO-DETR** | CDN + Mixed query + Iterative refinement |
| **RT-DETR** | AIFI + CCFM + Uncertainty query → real-time |
| **Co-DETR** | one-to-many auxiliary head → 학습 가속 |

$$\boxed{\text{DINO: contrastive denoising + mixed query → COCO 63.3}}$$
$$\boxed{\text{RT-DETR: hybrid encoder + uncertainty → 53.1 @ 108 FPS}}$$
$$\boxed{\text{Co-DETR: } L = L_{\text{DETR}} + \lambda_1 L_{\text{ATSS}} + \lambda_2 L_{\text{Faster}}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): CDN 의 noise scale 의 의미

$\delta_1, \delta_2$ 가 box size 에 비례. 절대값이 아닌 이유?

<details>
<summary>해설</summary>

작은 box 의 0.1 px noise 는 큰 영향, 큰 box 의 0.1 px 는 영향 미미. Scale-invariant 학습을 위해 box size 비례 noise.

이는 anchor parameterization (Ch2-03) 의 log-space encoding 과 유사한 motivation — scale invariance.

</details>

### 문제 2 (심화): Co-DETR 의 auxiliary head 가 inference 에 미치는 영향

학습에만 사용, inference 에서는 detr head 만. 진짜 학습 가속만의 효과인가?

<details>
<summary>해설</summary>

**효과**:
- Training time backbone 학습 가속 (auxiliary gradient flow)
- Final detr head 의 weight 가 더 well-trained
- **Inference 의 efficiency 동일** (auxiliary head 사용 안 함)

**Trade-off**:
- Training time 증가 (3 head 학습)
- GPU memory 증가
- 그러나 epochs 줄어 — 총 training cost 비슷

**결론**: free lunch 에 가깝지만 training infrastructure 비용 증가. production 에서 inference cost 동일이 가장 매력.

</details>

### 문제 3 (논문 비평): DETR 계열의 한계는 무엇인가?

DINO-DETR 이 SOTA 지만 production 점유율은 여전히 YOLO 가 우세. 왜?

<details>
<summary>해설</summary>

**DETR 의 잔존 한계**:
- Query 수 fixed (300–900) — crowded scene 에서 cap
- Backbone (Swin-L) 가 무거움 — edge 에 부담
- Training 에 large dataset 필수 (small dataset 에서 unstable)
- Production tooling (TensorRT 등) 후발 — YOLO 가 mature

**RT-DETR 의 시도**:
- Smaller backbone (R-50) 으로도 53 AP — competitive
- TensorRT support 추가
- 그러나 YOLO 의 ecosystem 과 격차 큼

**현실 (2024–2025)**:
- Academic SOTA: DINO-DETR 계열
- Production: YOLO + RT-DETR 의 mixed
- Edge: 여전히 YOLO 우세

**전망**: 5 년 안에 RT-DETR 의 후속이 production 의 절반 점유 가능. 그러나 YOLO 의 simplicity / ecosystem 도 무시 못 함.

</details>

---

<div align="center">

[◀ 이전](./04-deformable-detr.md) | [📚 README](../README.md) | [다음 ▶](../ch6-eval-dataset/01-coco.md)

</div>
