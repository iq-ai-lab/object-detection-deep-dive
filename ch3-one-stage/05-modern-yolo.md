# 05. YOLOv4/v5/v7/v8 — Modern YOLO 의 진화

## 🎯 핵심 질문

- YOLOv4 (Bochkovskiy 2020) 의 "bag of tricks" — Mosaic, CSPDarknet, PANet, CIoU, SAT — 가 각각 어떤 limitation 을 해결했는가?
- YOLOv5 (Ultralytics 2020+) 가 paper 없이 production framework 로 자리잡은 이유는? AutoAnchor 와 YAML config 의 의의는?
- YOLOv7 (Wang 2022) 의 Extended ELAN, model re-parameterization 이 학습-inference trade-off 를 어떻게 깨는가?
- YOLOv8 (Ultralytics 2023) 의 anchor-free 변형 + C2f module + Task-Aligned Assigner 가 왜 default 로 채택되었는가?
- "YOLO" 라는 이름이 동일하지만 알고리즘은 v1 과 v8 이 본질적으로 다른가?

## 🔍 왜 Modern YOLO 가 Production 의 표준이 되었는가

YOLOv4 이후 YOLO 는 더 이상 단일 paper 의 알고리즘이 아니라 **"continuously updated production framework"** 가 되었다. Ultralytics 의 YOLOv5/v8 은 매년 incremental 개선 — anchor-free transition (v5→v8), CSPNet 의 efficient block (C2f), Task-Aligned Assigner (TOOD 의 영감), production tooling (ONNX/TensorRT/CoreML export, distributed training). 결과: COCO mAP 50+ @ 100+ FPS — real-time SOTA 의 baseline. 이 챕터는 v4 부터 v8 까지의 architectural / training 진화를 추적.

## 📐 수학적 선행 조건

- **YOLOv3 architecture** (Ch3-02)
- **CIoU loss** (Ch1-02 정의 2.3)
- **FPN/PAN** (Ch2-04)
- **Mosaic augmentation**: 4 image 를 한 image 로 stitching
- **CSPNet (Cross Stage Partial)**: feature 의 절반만 dense path 로 → efficient
- **Task-Aligned Assigner**: classification + localization joint quality 로 positive sample 선택

## 📖 직관적 이해

```
YOLOv4 (2020) — "Bag of Freebies + Specials":

  Backbone: CSPDarknet53
    │
    ├── CSP (Cross Stage Partial): feature 절반만 dense path
    │   → 25% parameter 감소, accuracy 유지
    │
  Neck: PANet (FPN + bottom-up extra path)
    │
  Head: YOLO v3 head + CIoU loss + DIoU-NMS
    │
  Training tricks:
    • Mosaic augmentation: 4 image stitching → 다양한 context
    • CutMix
    • Self-Adversarial Training (SAT)
    • DropBlock (CNN 의 spatial dropout)
    • Class label smoothing
    • Cosine LR schedule
    • CIoU loss

YOLOv5 (Ultralytics 2020+) — "Production Framework":

  대표적 size: n / s / m / l / x (nano → xlarge)
  
  Backbone: CSPDarknet (variant)
  Neck: PAN
  Head: anchor-based (initially) → anchor-free (v8 부터)
  
  Training:
    • AutoAnchor: dataset 의 GT 분포에 맞춰 자동 k-means
    • Hyperparameter evolution (Genetic Algorithm)
    • EMA (Exponential Moving Average)
    • mosaic + flip + HSV augmentation
    • CIoU loss (default)

YOLOv7 (Wang 2022):

  ELAN (Efficient Layer Aggregation Network):
    수많은 short-cut 으로 gradient flow 향상
  
  Model Re-parameterization:
    • Training: 복잡한 multi-branch
    • Inference: 단일 branch 로 fold (RepVGG idea)
    → 같은 inference cost 로 더 강력한 학습
  
  Auxiliary head training:
    • Coarse + fine head 동시 학습
    • Inference 시 fine head 만 사용
  
  COCO mAP 56.8 @ 161 FPS (YOLOv7-X)

YOLOv8 (Ultralytics 2023):

  Anchor-Free + Task-Aligned Assigner
  
  C2f module:
    • CSPNet 의 변형, 더 많은 gradient flow
    • C3 (v5) → C2f (v8): bottleneck path 단순화
  
  Decoupled head:
    • cls / box 의 별도 conv branch (FCOS 영감)
  
  Task-Aligned Assigner (TOOD 영감):
    • positive 후보 선택 시 cls 와 IoU 의 joint quality
    • s = p^α · IoU^β
    • top-k by s 가 positive
  
  COCO mAP 53.9 (YOLOv8x), 37.3 (YOLOv8n)
```

**비유**: YOLO v1 이 "단일 알고리즘" 이라면 modern YOLO 는 "Linux distribution" — 매년 업데이트, 다양한 size variant, production tooling. paper 가 아닌 GitHub 가 reference.

## ✏️ 엄밀한 정의

### 정의 MY.1: CSPNet Block

CSP (Wang 2019) 의 핵심: feature $x$ 를 두 파트 $x = (x_1, x_2)$ 로 split, 한쪽만 dense path 통과:
$$y = \text{Concat}(x_1, \text{DenseBlock}(x_2))$$

이로써 (1) gradient flow duplication 회피, (2) parameter ~25% 감소, (3) accuracy 유지/향상.

### 정의 MY.2: Mosaic Augmentation

4개의 random image 를 random 비율로 자르고 stitching → 한 batch image. GT box 는 새 위치에 맞춰 변환 (clipping 포함).

효과:
- batch 당 effective batch size 4×
- multi-context awareness
- small object 의 학습 신호 증가 (작은 이미지 + 작은 box)

### 정의 MY.3: PANet (Path Aggregation Network)

FPN 의 top-down 후 bottom-up 추가:
$$N_l = \text{Conv}_{3\times 3}(P_l) + \text{Downsample}(N_{l-1})$$

각 $N_l$ 가 high-level + low-level 둘 다 정보 포함. small + large object 모두 detection 강화.

### 정의 MY.4: Re-parameterization (RepVGG / YOLOv7)

학습 시: multi-branch (3×3 + 1×1 + identity).
Inference 시: 동등한 단일 3×3 conv 로 fold (analytical):
$$W_{\text{fold}} = W_{3\times 3} + \text{Pad}(W_{1\times 1}) + \text{Identity}$$

학습-inference 의 representation 분리 — 무료 inference 가속.

### 정의 MY.5: Task-Aligned Assigner (YOLOv8)

각 anchor / location 의 alignment score:
$$s = p^\alpha \cdot u^\beta$$

- $p$: predicted class probability (해당 GT class)
- $u$: predicted box 와 GT 의 IoU
- $\alpha = 1, \beta = 6$ (default)

Top-$k$ by $s$ ($k = 13$) 가 positive — classification 과 localization 둘 다 좋은 anchor 만 학습.

## 🔬 정리와 증명

### 정리 MY.1: CSPNet 의 Gradient Flow Efficiency

**명제**: CSPNet 의 split + concat 은 backprop 시 gradient duplication 을 방지하여 학습 안정.

**증명 (스케치)**: standard DenseNet 은 $y = \text{Concat}(x, F(x))$ — $\partial y / \partial x$ 가 두 path 모두에서 흐름. CSPNet: $y = \text{Concat}(x_1, F(x_2))$ — $\partial y / \partial x_1$ 는 identity, $\partial y / \partial x_2$ 는 $F$ 의 gradient — 두 path 가 disjoint → gradient 가 더 간섭 적게 흐름. $\square$

> 💡 **결과**: 같은 parameter 수에서 CSPNet 이 DenseNet 보다 학습 빠름 + 약간 우수.

### 정리 MY.2: Re-parameterization 의 Equivalence

**명제**: training 의 multi-branch 와 inference 의 single 3×3 conv 가 정확히 same function.

**증명**: 3×3 conv $W_3$, 1×1 conv $W_1$ (channel matching), identity $I$ 의 합은 linear 연산 — 모두 conv 로 표현 가능. 1×1 conv $W_1$ 을 0-padded 3×3 으로 변환, identity 를 unit 3×3 (center 1) 으로 변환. 합 $W_3 + W_1' + W_I$ 가 단일 3×3 conv. $\square$

> 💡 **결과**: 학습 시 multi-branch 의 표현력, inference 시 single conv 의 효율 — free lunch.

### 정리 MY.3: Anchor-Free 가 anchor-based 보다 성능 우위 (Modern)

**관찰**: YOLOv5 (anchor-based) 와 YOLOv8 (anchor-free) 의 같은 size 에서 mAP 비교.

**원인**:
1. **Hyperparameter 감소**: anchor scale × ratio 제거 → 6 → 0
2. **Task-Aligned Assigner**: cls + IoU joint score 가 anchor 매칭보다 더 정확
3. **Decoupled head**: cls / box 분리 → multi-task interference 감소

**결과**: YOLOv8 이 같은 model size 에서 v5 대비 +1–2 mAP 일관 우위.

> 💡 **함의**: anchor 의 historical 역할은 컸지만 modern training 으로 자동화 가능 — anchor-free 가 best practice.

### 정리 MY.4: Modern YOLO 의 mAP-FPS Pareto 우위

**관찰**: COCO val mAP vs FPS (TensorRT, V100):

| Model | mAP | FPS |
|-------|-----|-----|
| Faster R-CNN+FPN R-50 | 36.2 | ~7 |
| RetinaNet R-50 | 35.7 | ~12 |
| YOLOv3 (608) | 33.0 | 35 |
| YOLOv5n | 28.0 | 250+ |
| YOLOv5x | 50.7 | 50 |
| YOLOv8x | 53.9 | 60 |
| YOLOv7-X | 56.8 | 161 |

YOLOv7-X 가 두 axis 모두에서 Pareto-dominant — 가장 정확하면서 가장 빠름.

> 💡 **결론**: modern YOLO 가 production 에서 default 가 된 이유 — speed-accuracy 모두 SOTA.

## 💻 구현 검증

### 실험 1: Ultralytics YOLOv8 사용

```python
# pip install ultralytics
from ultralytics import YOLO

# Pretrained 로드
model = YOLO('yolov8n.pt')

# Inference
results = model('https://ultralytics.com/images/bus.jpg')
for r in results:
    print(f"Detections: {len(r.boxes)}")
    print(f"Boxes (xyxy): {r.boxes.xyxy}")
    print(f"Classes: {r.boxes.cls}")
    print(f"Confidences: {r.boxes.conf}")

# Fine-tuning (toy example)
# model.train(data='coco128.yaml', epochs=10, imgsz=640)
```

### 실험 2: CSP Block 직접 구현

```python
import torch
import torch.nn as nn

class CSPBlock(nn.Module):
    def __init__(self, in_ch, out_ch, n_bottleneck=3):
        super().__init__()
        c = out_ch // 2
        self.cv1 = nn.Conv2d(in_ch, c, 1)
        self.cv2 = nn.Conv2d(in_ch, c, 1)
        self.cv3 = nn.Conv2d(c * 2, out_ch, 1)
        self.bottlenecks = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.SiLU())
            for _ in range(n_bottleneck)
        ])
    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.bottlenecks(self.cv2(x))
        return self.cv3(torch.cat([y1, y2], 1))

block = CSPBlock(64, 128)
out = block(torch.randn(1, 64, 32, 32))
print(out.shape)  # (1, 128, 32, 32)
```

### 실험 3: Re-parameterization Fold

```python
def fuse_repvgg(conv3, conv1, identity_ch):
    """3×3 + 1×1 + identity 를 단일 3×3 으로"""
    # 3×3 weight
    w3 = conv3.weight.data
    # 1×1 → 3×3 (zero padding)
    w1 = conv1.weight.data
    w1_padded = torch.zeros_like(w3)
    w1_padded[:, :, 1, 1] = w1[:, :, 0, 0]
    # identity → 3×3
    n_ch = identity_ch
    w_id = torch.zeros_like(w3)
    for i in range(n_ch):
        w_id[i, i, 1, 1] = 1.0
    return w3 + w1_padded + w_id

# 학습 시 multi-branch 의 결과와 inference 시 fused 결과가 동일
```

### 실험 4: Task-Aligned Assigner Demo

```python
def task_aligned_score(pred_cls_prob, pred_iou, alpha=1.0, beta=6.0):
    """s = p^α · IoU^β — TOOD/YOLOv8 의 alignment score"""
    return pred_cls_prob**alpha * pred_iou**beta

# 가짜: 100 anchor, 각각 cls prob + IoU
pred_p = torch.rand(100)
pred_i = torch.rand(100)
score = task_aligned_score(pred_p, pred_i)
top_k_idx = score.topk(13).indices
print(f"Top-13 alignment indices: {top_k_idx[:5].tolist()}")
# 이 13 anchor 가 positive — cls + loc 둘 다 좋은 anchor
```

## 🔗 실전 활용

| Application | 권장 model |
|-------------|------------|
| Edge / mobile (latency 우선) | YOLOv8n / YOLOv5n |
| Server real-time | YOLOv8m / YOLOv7 |
| Highest accuracy real-time | YOLOv8x / YOLOv7-X |
| Custom dataset fine-tuning | YOLOv8 (Ultralytics framework) |
| Production deployment | TensorRT / ONNX export |

ultralytics 의 ecosystem: training (CLI/Python), validation, prediction, export (12+ format), HUB (cloud training).

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Mosaic augmentation 의존** | dataset shift 에 sensitive | small dataset 에서 over-augmentation 위험 |
| **Anchor-free + assignment heuristic** | TAL 의 hyperparameter ($\alpha=1, \beta=6$) | dataset 에 따라 tuning |
| **Backbone modular dependency** | Ultralytics framework 종속 | reproducibility 어려움 |
| **License 변경** | YOLOv5/v8 의 AGPL → 상업 사용 주의 | 다른 라이선스 모델 별도 |

## 📌 핵심 정리

| Version | 핵심 변경 | 의의 |
|---------|----------|------|
| **YOLOv4** | CSPDarknet, PANet, Mosaic, CIoU | bag of tricks 종합 |
| **YOLOv5** | AutoAnchor, hyper evolution, EMA | production framework |
| **YOLOv7** | ELAN, re-parameterization | 학습-inference 분리 |
| **YOLOv8** | Anchor-free, C2f, TAL | modern production default |

$$\boxed{\text{YOLOv8: anchor-free + Task-Aligned Assigner } s = p^\alpha \cdot u^\beta}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): Mosaic 이 batch size 를 어떻게 augment 하는가?

batch size 16 + mosaic 사용. effective sample 수는?

<details>
<summary>해설</summary>

Mosaic 은 4 image 를 한 image 로 결합. 따라서 한 mosaic image 는 4 image 의 information 포함.

batch 16 mosaic image = 64 effective image. small object 학습에 특히 도움 (작은 image 의 GT 가 더 작아짐).

다만 mosaic 의 아티팩트 (stitching boundary) 가 학습에 노이즈 — 학습 끝부분에 mosaic 끄는 게 일반 (Ultralytics default: 마지막 10 epoch mosaic off).

</details>

### 문제 2 (심화): Re-parameterization 의 학습 효과

학습 multi-branch + inference single conv 의 학습 효과는 실제로 multi-branch 의 표현력만큼 클까?

<details>
<summary>해설</summary>

**Pro**: gradient flow 가 다양한 path → optimization landscape 가 더 smooth → 학습 안정.

**Con**: parameter 수 자체는 증가하지 않음 (linear 연산이므로 동등 single conv) → capacity 늘지 않음.

**실험적**: RepVGG 가 ResNet 과 비슷한 mAP 달성. multi-branch 의 표현력은 이론적으로 single conv 와 동일이지만 학습 dynamics 가 더 좋음.

**유사 idea**: ConvNeXt (Liu 2022) 도 inference 시 단순한 구조, 학습 시 다양한 normalization/activation 시도.

</details>

### 문제 3 (논문 비평): YOLO 의 paper-less 진화 — 학술적 책임?

YOLOv5/v8 은 paper 없이 GitHub 에서 진화. peer review 없는 것이 학술적으로 문제인가?

<details>
<summary>해설</summary>

**찬성 (paper-less OK)**:
- production-driven 개선 — 실용적 가치 명확
- ablation 은 GitHub issue / wandb 에서 공개
- Ultralytics 가 documentation 충실

**반대**:
- reproducibility 어려움 (specific commit 없으면 결과 다름)
- novelty 의 명확한 attribution 부재 (예: anchor-free transition 의 theoretical contribution?)
- academic citation 곤란

**중도**:
- YOLOv4 (paper 있음, Bochkovskiy 2020) → YOLOv7 (paper 있음, Wang 2022) — paper-tracked variant
- YOLOv5/v8 은 framework 로 봐야 함, 단일 알고리즘이 아님

**결론**: production 의 실용 가치와 academic rigor 의 trade-off — 둘 다 가치 있고 공존. 그러나 reproducibility 를 위해서는 specific version 명시 필수.

</details>

---

<div align="center">

[◀ 이전](./04-focal-loss.md) | [📚 README](../README.md) | [다음 ▶](./06-rtdetr-rtmdet.md)

</div>
