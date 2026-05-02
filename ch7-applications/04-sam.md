# 04. Foundation Models — SAM (Segment Anything, Kirillov 2023)

## 🎯 핵심 질문

- "Segment Anything" 의 promptable segmentation 이 정확히 무엇이고, classical mask R-CNN 과 어떻게 다른가?
- SAM 의 architecture: ViT-H image encoder (632M param) + lightweight prompt encoder + mask decoder — 각 component 의 역할은?
- SA-1B (1.1B mask) 의 data engine — model-in-the-loop annotation 의 작동 mechanism?
- Detection 과의 결합 (Grounded-SAM, Detic+SAM): box → mask zero-shot pipeline 의 의의?
- SAM 이 detection 의 paradigm 을 어떻게 바꾸는가 — closed-set → promptable, supervised → foundation?

## 🔍 왜 SAM 이 Detection / Segmentation 의 New Paradigm 인가

SAM (Meta AI, Kirillov 2023) 은 segmentation 의 **GPT 같은 foundation model** — promptable interface, zero-shot transfer, massive pretraining (SA-1B). 단일 model 이 임의 image, 임의 class, 임의 prompt 에 대해 reasonable mask 출력. Detection community 는 SAM 을 (1) instance segmentation 의 zero-shot 경로 (Grounded-SAM), (2) annotation tool (학습 dataset 자동 생성), (3) downstream task 의 backbone 으로 활용. Segmentation 의 closed-set 시대 종말을 알리는 milestone.

## 📐 수학적 선행 조건

- **Vision Transformer** (ViT, Dosovitskiy 2020)
- **Cross-attention** (Transformer)
- **Promptable model**: input prompt 에 conditional output
- **Foundation model**: large-scale pretraining + transfer

## 📖 직관적 이해

```
Promptable Segmentation:

  Image
    ↓
  Image Encoder (ViT-H, 632M param) — 한 번 forward
    ↓
  Image embedding (256×64×64)
    ↓
  ┌────────────────────────────────────────┐
  │  Prompt Encoder (lightweight)          │
  │    - Point: (x, y, ±)                  │
  │    - Box: (x1, y1, x2, y2)              │
  │    - Mask: image-level binary          │
  │    - Text: CLIP text feature           │
  └─────────────┬──────────────────────────┘
                ↓ Sparse + dense embedding
  ┌──────────────────────────────────────┐
  │  Mask Decoder (lightweight)          │
  │    - 2 layer cross-attention           │
  │    - Output: 3 mask + 3 IoU score     │
  │    - Interactive refinement (multi-mask)│
  └──────────────────────────────────────┘
                ↓
  Instance Mask + IoU prediction

Why "Anything"?

  Class-agnostic: 학습 시 class label 없이 mask 만 학습
  Promptable: 사용자 prompt 가 "어느 object" 결정
  Zero-shot: 학습에 없던 class / domain 에서 동작
  Multi-modal prompts: point + box + text 자유 결합

SA-1B Data Engine — Model-in-the-Loop:

  Stage 1: Manual annotation (~100k mask)
  ↓ Train initial SAM
  
  Stage 2: Semi-automatic
    - Annotator 가 confident 한 mask 만 검증
    - Rest 는 SAM auto-generation
  ↓ Re-train with new data
  
  Stage 3: Fully automatic
    - 32×32 grid prompt 로 SAM 이 모든 mask 생성
    - 1.1B mask, 11M image
  
  → Model improves data, data improves model

SAM 의 Detection 응용 (Grounded-SAM):

  Text query: "the dog wearing a red collar"
    ↓ GroundingDINO (Ch6-03)
  Bounding boxes
    ↓ box → SAM prompt
  Instance masks
  
  → Zero-shot instance segmentation pipeline
  → 학습 / annotation 없음
```

**비유**: SAM 은 "마법의 가위" — 사진과 함께 "여기 자르고 싶어" (point/box) 가리키면 정확히 그 object 를 잘라줌. 어떤 사진, 어떤 object, 어떤 prompt 에도. 이전의 "특정 80 class 만 인식하는 가위" (Mask R-CNN) 와 본질적 차이.

## ✏️ 엄밀한 정의

### 정의 SAM.1: SAM Architecture

세 components:

1. **Image Encoder** $f_I$: ViT-H/16 (632M), MAE pretrained + SA-1B finetuned. output $E_I \in \mathbb{R}^{256 \times 64 \times 64}$.

2. **Prompt Encoder** $f_P$: 
   - Point: positional encoding + learnable embedding (positive/negative)
   - Box: positional encoding + 2 learnable embeddings
   - Mask: 4 conv layer
   - Text: CLIP text encoder
   
   Output: sparse $\in \mathbb{R}^{n_p \times 256}$, dense $\in \mathbb{R}^{256 \times 64 \times 64}$

3. **Mask Decoder** $f_M$: 2-layer transformer with cross-attention. Output: 3 mask + 3 IoU score (multi-output for ambiguity).

### 정의 SAM.2: Multi-Mask Output for Ambiguity

prompt 가 ambiguous (예: 점 하나가 사람 또는 사람의 옷에 해당) 시 SAM 은 **3 mask** 출력:
- whole, part, sub-part

각 mask 의 IoU prediction 으로 ranking.

학습: 가장 가까운 GT mask 의 loss 만 backprop (rest 는 무시).

### 정의 SAM.3: SA-1B Dataset

- **11M images**, geographically diverse
- **1.1B mask annotations** (model-in-the-loop)
- Class-agnostic — class label 없음
- Largest segmentation dataset (COCO 의 ~100×)

### 정의 SAM.4: Promptable Segmentation Task

input: image $I$, prompt $P$. output: mask $M \in \{0, 1\}^{H \times W}$.

prompt 형태:
- Point: $\{(x_i, y_i, \pm)\}$
- Box: $(x_1, y_1, x_2, y_2)$
- Mask: previous prediction
- Text (research, not in original SAM)

### 정의 SAM.5: Mobile / Efficient SAM Variants

- **MobileSAM**: ViT-Tiny image encoder (5M param) — edge device 가능
- **EfficientSAM**: 학습 efficient, 비슷한 quality
- **FastSAM**: YOLOv8-seg backbone, 50× 빠름
- **SAM2** (2024): video segmentation 통합

### 정의 SAM.6: Grounded-SAM Pipeline

```
text query → GroundingDINO → boxes
boxes → SAM (box prompt) → masks
```

zero-shot text-to-mask. text 의 자연어 표현이 mask 로 변환.

## 🔬 정리와 증명

### 정리 SAM.1: Image Encoder 의 Re-use

**명제**: ViT-H 의 image embedding 은 image 당 한 번 계산 — 여러 prompt 가 같은 image embedding 재사용.

**증명**: SAM architecture 의 핵심 design. ViT-H forward (~50ms on V100) 가 가장 큰 cost. prompt encoder + mask decoder (~50ms 합) 는 image 당 여러 번 호출 가능.

따라서 interactive segmentation (사용자 가 점 클릭 / drag) 시 first prompt 후 빠른 response. $\square$

> 💡 **결과**: real-time interactive UI 가능. annotation tool 의 핵심.

### 정리 SAM.2: SA-1B Scale 의 Critical 성

**명제**: SAM 의 zero-shot generalization 이 SA-1B scale (1.1B mask) 에 의존.

**증명 (실험적, paper)**:
- 100k mask training: COCO mask AP 60
- 10M mask: 75
- 1.1B mask: 87 (+27 from 100k)

scale 이 zero-shot quality 의 main driver. 단순 architectural change 보다 큰 영향. $\square$

> 💡 **함의**: foundation model 의 success 의 핵심은 architecture 보다 data scale. CLIP, GPT 와 같은 lesson.

### 정리 SAM.3: Multi-Mask Output 이 Ambiguity 자연 처리

**명제**: 단일 mask output 은 ambiguous prompt 에서 학습 불가.

**증명**: point at "사람 의 옷" — GT 가 사람 (whole) 또는 옷 (part) 둘 다 가능. Single mask 의 학습은 두 GT 간 평균 — bad mask. Multi-mask 는 둘 다 학습 → 사용자가 선택. $\square$

> 💡 **결과**: SAM 의 design choice — ambiguity 를 architectural level 에서 인정 + 처리.

### 정리 SAM.4: Detection 과의 자연스러운 Pipeline

**명제**: detection (box) → SAM (mask) 가 zero-shot instance segmentation 의 efficient 경로.

**증명 (실험)**: COCO instance seg:
- Mask R-CNN (specialized): mask AP 38
- DETR + Mask head: 36
- GroundingDINO + SAM (zero-shot): 28
- Mask2Former (specialized): 47

zero-shot 은 specialized 보다 약하지만, 학습 / annotation 비용 0. fine-tuning 으로 격차 좁힐 수 있음. $\square$

> 💡 **함의**: production 에서 빠른 prototyping 가능. 학습 dataset 만들기에도 활용.

## 💻 구현 검증

### 실험 1: SAM Inference (Box Prompt)

```python
# pip install segment-anything
from segment_anything import sam_model_registry, SamPredictor
import torch
import numpy as np
from PIL import Image

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth")
sam.to('cuda')
predictor = SamPredictor(sam)

img = np.array(Image.open('cat.jpg'))
predictor.set_image(img)  # ViT-H forward, image embedding cache

# Box prompt
input_box = np.array([100, 100, 400, 400])
masks, scores, logits = predictor.predict(
    box=input_box,
    multimask_output=False,  # single best mask
)
print(f"Mask shape: {masks.shape}, score: {scores[0]:.3f}")
```

### 실험 2: SAM with Point Prompt + Multi-Mask Output

```python
# Point prompt — ambiguity 의 multi-mask
input_point = np.array([[300, 300]])
input_label = np.array([1])  # positive

masks, scores, _ = predictor.predict(
    point_coords=input_point,
    point_labels=input_label,
    multimask_output=True,  # 3 mask 출력
)
print(f"Generated {len(masks)} masks with scores {scores}")
# 보통 whole / part / sub-part 의 3 가지
```

### 실험 3: Automatic Mask Generation (32×32 grid)

```python
from segment_anything import SamAutomaticMaskGenerator

mask_generator = SamAutomaticMaskGenerator(sam)
masks_auto = mask_generator.generate(img)
print(f"Generated {len(masks_auto)} masks automatically")
for m in masks_auto[:3]:
    print(f"  area: {m['area']}, IoU: {m['predicted_iou']:.3f}")
# 32x32 grid 의 점 prompt 로 image 의 모든 segment 생성
```

### 실험 4: Grounded-SAM Pipeline

```python
# GroundingDINO + SAM 결합
# 1. GroundingDINO 로 text → boxes (Ch6-03 의 코드 참조)
boxes_from_dino = torch.tensor([[100, 100, 200, 200], [250, 150, 350, 280]])  # placeholder

# 2. 각 box 를 SAM 의 prompt 로
masks_grounded = []
for box in boxes_from_dino:
    box_np = box.cpu().numpy()
    m, _, _ = predictor.predict(box=box_np, multimask_output=False)
    masks_grounded.append(m[0])

print(f"Grounded-SAM: {len(masks_grounded)} masks for {len(boxes_from_dino)} boxes")
# Result: text query → bounding box → mask, all zero-shot
```

## 🔗 실전 활용

| Use case | Approach |
|----------|---------|
| **Interactive annotation** | SAM (point/box prompt UI) |
| **Zero-shot instance seg** | Grounded-SAM |
| **Auto-labeling** | Auto mask generator |
| **Image editing** | SAM mask + inpainting (e.g., LaMa) |
| **Medical imaging** | MedSAM, SAM-Med (fine-tune) |
| **Edge / mobile** | MobileSAM, FastSAM |
| **Video segmentation** | SAM2 (2024) |
| **3D / volumetric** | SAM-3D variants |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Class-agnostic** | "어떤 class" 정보 없음 | classification 별도 필요 |
| **ViT-H size** | 632M param, 메모리 큼 | MobileSAM/FastSAM 으로 edge |
| **Text prompt 미공개** | open SAM 은 box/point 만 | research variant 만 text 지원 |
| **Domain shift** | medical, satellite 등 약점 | MedSAM 등 fine-tune 필요 |
| **Boundary detail** | very fine boundary 약 | post-process / matting 필요 |
| **3D / temporal 부재** | 2D image only (original) | SAM2 이 video |

## 📌 핵심 정리

| Component | 역할 |
|-----------|------|
| **Image Encoder (ViT-H)** | 한 번 forward, image-level feature |
| **Prompt Encoder** | point/box/mask/text → embedding |
| **Mask Decoder** | image emb + prompt emb → mask |
| **SA-1B (1.1B mask)** | foundation pretraining data |
| **Multi-mask output** | ambiguity handling |
| **Promptable** | zero-shot transfer |

$$\boxed{\text{SAM}: I \xrightarrow{\text{ViT-H}} E_I; (E_I, P) \xrightarrow{\text{decoder}} M}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): SA-1B 의 1.1B mask 의 의미

COCO 의 1.5M mask vs SA-1B 의 1.1B mask. ~700× 차이의 영향?

<details>
<summary>해설</summary>

**Scale 의 영향**:
- More objects: 더 다양한 shape, size, class
- Geographic diversity: SA-1B 는 11M image global
- Long-tail coverage: rare object 도 충분 sample

**그러나**:
- Quality (manual annotation 정확도) 는 COCO 가 우위
- Class label 없음 (SAM 은 class-agnostic)
- 일부 mask 가 model-generated → noise

**결론**: scale 이 quality 보다 우선 — foundation model 의 lesson. CLIP (400M image-text), SAM (1.1B mask) 모두 같은 pattern.

</details>

### 문제 2 (심화): SAM 의 Class-Agnostic 한계

instance segmentation 에서 class label 이 필요한데 SAM 은 mask 만. 어떻게 결합?

<details>
<summary>해설</summary>

**Detect-then-segment**:
- GroundingDINO (text → box, class) + SAM (box → mask)
- Mask R-CNN (box, class) + SAM (refine mask)

**Classify-after-segment**:
- SAM (auto mask) + CLIP (mask 의 class 분류)
- Mask 의 visual feature 를 separate classifier 에 입력

**Joint**:
- SAM-CLIP variant: SAM + CLIP fine-tune
- Semantic SAM: class label 추가 학습

**Production**: GroundingDINO + SAM 이 가장 단순한 zero-shot solution. specific class 가 알려진 application 은 별도 classifier.

</details>

### 문제 3 (논문 비평): SAM 이 detection 의 미래인가?

SAM 이 segmentation 을 평정 — detection 도 같은 foundation paradigm 으로?

<details>
<summary>해설</summary>

**SAM 의 lesson — detection 에 적용 시도**:
- DINO-SAM, Detectron2 + SAM
- GroundingDINO + SAM (이미 detection foundation 의 prequel)

**Challenges**:
- Detection 은 box + class — class taxonomy 의 무한 가능성
- Mask 와 달리 box 는 약한 structure (4 scalar)
- Pretraining data 를 mask 처럼 모으기 어려움

**현재 시도**:
- **GroundingDINO**: open-vocab detection foundation (Ch6-03)
- **OWL-ViT**: CLIP-based detection
- **Florence-2 (Microsoft 2024)**: vision foundation 통합

**전망**:
- 2025+: detection 도 foundation model dominant
- Single model: detection + segmentation + classification + caption
- Mask2Former + SAM + GroundingDINO 가 통합되는 방향

**결론**: SAM 은 segmentation 의 GPT-3 moment. Detection 의 GPT-3 moment 가 다가오는 중.

</details>

---

<div align="center">

[◀ 이전](./03-panoptic-mask2former.md) | [📚 README](../README.md) | [🏠 처음으로](../README.md)

</div>
