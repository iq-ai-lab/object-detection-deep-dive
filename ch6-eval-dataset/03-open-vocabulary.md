# 03. Open-Vocabulary Detection — CLIP · OWL-ViT · GroundingDINO

## 🎯 핵심 질문

- Closed-set detection 의 fixed K-class assumption 이 왜 본질적 한계이고, open-vocabulary 가 어떻게 이를 깨는가?
- CLIP 의 contrastive image-text pretraining 이 어떻게 detection head 에 transfer 되는가?
- OWL-ViT (Minderer 2022) 의 simple zero-shot transfer vs GroundingDINO (Liu 2023) 의 cross-modality fusion 의 architectural 차이?
- Open-vocabulary 의 두 axis: **vocabulary size** (closed K → open) 와 **prompt flexibility** (class name → free phrase)?
- Grounded-SAM 의 open-vocabulary detection + segmentation 결합이 production 에 미치는 영향?

## 🔍 왜 Open-Vocabulary 가 Detection 의 Paradigm Shift 인가

Faster R-CNN ~ DINO-DETR 까지 모든 detector 는 **fixed K-class classification head** 를 가짐 — training 시 결정된 vocabulary 만 detect. 그러나 real-world 는 long-tail + open-set: 학습에 없는 class, 새로운 phrase ("the man with red hat"), unseen domain 의 detection 이 필요. CLIP 의 image-text alignment 이 detection 에 transfer 되며 **classification head 를 text embedding 으로 대체** — closed-set 의 architectural assumption 을 본질적으로 해체. OWL-ViT, GLIP, GroundingDINO 가 이 흐름을 production-grade 로 발전시킴.

## 📐 수학적 선행 조건

- **CLIP** (Radford 2021): contrastive image-text pretraining
- **Cross-modality attention**: image feature ↔ text feature
- **Phrase grounding**: text phrase → image region 매칭
- **Open-set classification**: unseen class 의 prediction

## 📖 직관적 이해

```
Closed-Set vs Open-Vocabulary:

  Closed-Set (Faster R-CNN, YOLO):
  
    Image →  Backbone  →  K-way classification head
                          ┌─────────────┐
                          │  cat: 0.3   │
                          │  dog: 0.6   │  ← fixed K class
                          │  car: 0.05  │
                          │  ...        │
                          └─────────────┘
    
    Test 시 새 class "raccoon" → 학습 안 됨 → 출력 못함

  Open-Vocabulary (OWL-ViT, GroundingDINO):
  
    Image       Text query: "raccoon"
      ↓               ↓
    ImgEnc          TextEnc (CLIP)
      ↓               ↓
       feature embedding ← 같은 latent space
      ↓
    Box prediction + score = sim(img_feat, text_feat)
    
    Test 시 새 class "raccoon" → text encoder 가 처리 → detection 가능

OWL-ViT — Simple Zero-Shot:

  Image → ViT (CLIP backbone)
       → patch features (HW, d)
       → MLP head: per-patch (box, embedding)
  
  Text "raccoon" → CLIP text encoder
                → text embedding (d)
  
  Score per patch = cos_sim(img_patch_emb, text_emb)
  
  → 매우 단순, 어떤 class 도 zero-shot 가능

GroundingDINO — Cross-Modality Fusion:

  Image → Swin → multi-scale features
  Text  → BERT → token features
  
  Cross-modality fusion module:
    - Image features 와 text features 의 self-attention (concat)
    - 두 modality 의 feature 가 서로 영향
  
  Decoder: image feature + text feature 의 joint representation
  → query 가 fine-grained phrase grounding 가능
  
  e.g., "the cat sitting on the chair" 같은 multi-word query

Grounded-SAM Pipeline:

  Image + text query
    ↓ (GroundingDINO)
  Detected boxes + scores
    ↓ (SAM, with box as prompt)
  Instance masks
  
  → text → detection → segmentation 의 zero-shot pipeline
```

**비유**: Closed-set 이 "고정된 메뉴" 식당이라면, open-vocabulary 는 "주문 받기" 식당 — 새 음식 (class) 도 그때그때 만들어줌. CLIP 의 text embedding 이 "주문" 의 universal language.

## ✏️ 엄밀한 정의

### 정의 OV.1: Closed-Set vs Open-Set Detection

**Closed-set**: $\mathcal{C}_{\text{train}} = \mathcal{C}_{\text{test}}$, model 은 fixed $K$-class classifier.

**Open-vocabulary**: $\mathcal{C}_{\text{train}} \subset \mathcal{C}_{\text{test}}$. test 시 임의 class (또는 phrase) 도 detect 가능.

### 정의 OV.2: CLIP Image-Text Embedding

CLIP (Radford 2021):
- Image encoder $f_I : \mathcal{I} \to \mathbb{R}^d$
- Text encoder $f_T : \text{Text} \to \mathbb{R}^d$
- Contrastive pretraining on 400M image-text pair:
$$\mathcal{L}_{\text{CLIP}} = -\log \frac{\exp(\cos(f_I(I), f_T(T))/\tau)}{\sum_{T'} \exp(\cos(f_I(I), f_T(T'))/\tau)}$$

**결과**: 같은 의미의 image 와 text 가 비슷한 embedding.

### 정의 OV.3: OWL-ViT Architecture

ViT-CLIP backbone + box head:
$$\hat b_i = \text{MLP}_{\text{box}}(p_i), \quad \hat e_i = \text{MLP}_{\text{emb}}(p_i)$$

각 patch $p_i$ 에서 box + embedding 동시 prediction.

Class score for query $T$:
$$s_i(T) = \cos(\hat e_i, f_T(T))$$

### 정의 OV.4: GLIP Phrase Grounding (Li 2022)

Image $I$ + caption $T$ (multiple object references). Goal: 각 noun phrase 를 image region 에 ground.

학습: phrase $T_p \subset T$ 와 box $b$ 의 alignment loss:
$$\mathcal{L} = -\log P(b | T_p, I) = -\log \frac{\exp(s(b, T_p))}{\sum_{b'} \exp(s(b', T_p))}$$

### 정의 OV.5: GroundingDINO Cross-Modality Module

image feature $X_I \in \mathbb{R}^{HW \times d}$, text feature $X_T \in \mathbb{R}^{L \times d}$. Cross-modality enhancement:

1. Self-attention on image: $X_I \leftarrow \text{SelfAttn}(X_I)$
2. Self-attention on text: $X_T \leftarrow \text{SelfAttn}(X_T)$
3. Image-to-text cross attention: $X_I \leftarrow \text{CrossAttn}(X_I, X_T, X_T)$
4. Text-to-image cross attention: $X_T \leftarrow \text{CrossAttn}(X_T, X_I, X_I)$
5. FFN

repeated $L_{\text{enc}}$ times. 두 modality feature 가 mutual 영향.

### 정의 OV.6: Open-Vocabulary AP

평가:
- Train: subset $\mathcal{C}_{\text{base}}$
- Test: $\mathcal{C}_{\text{base}} \cup \mathcal{C}_{\text{novel}}$ — base + novel
- $\text{AP}_{\text{base}}, \text{AP}_{\text{novel}}, \text{AP}_{\text{all}}$

novel class 에서 reasonable AP → open-vocabulary 의 success.

LVIS open-vocab benchmark: rare = novel, common+frequent = base.

## 🔬 정리와 증명

### 정리 OV.1: CLIP Embedding 의 Detection Transfer

**명제**: CLIP 의 text embedding 이 unseen class 도 reasonable detection score 를 낼 수 있다.

**증명 (실험적)**: ViLD (Gu 2021) 의 실험: COCO 80 class 로 학습된 detector 의 classification head 를 CLIP text embedding 으로 교체:
- Base class (COCO): 약간 손실 (-2 mAP)
- Novel class (LVIS rare): 0 → 27.8 AP_r

→ CLIP embedding 이 unseen class 의 visual feature 와 align 된 prior 제공. $\square$

> 💡 **함의**: closed-set head 가 architectural bottleneck — text embedding 이 자연스러운 generalization.

### 정리 OV.2: Cross-Modality Fusion 의 우위 (GroundingDINO vs OWL-ViT)

**명제**: cross-modality fusion 이 simple zero-shot transfer 보다 fine-grained phrase grounding 에 우수.

**증명 (실험)**:
- OWL-ViT: simple text-image cosine — single noun ("cat") 에 강
- GroundingDINO: cross-modality fusion — phrase ("the cat with collar") 에 우수

phrase grounding benchmark (Flickr30k):
- OWL-ViT: ~70 R@1
- GroundingDINO: ~85 R@1

phrase 의 modifier (color, location, attribute) 정보가 cross-modality 에서 image 의 specific region 과 align. $\square$

> 💡 **함의**: real-world 의 detection 은 다양한 phrase — production 은 GroundingDINO 류가 우위.

### 정리 OV.3: GroundingDINO 가 Open-Set 에서 SOTA

**관찰**: COCO zero-shot (training 에 COCO 보지 않음) — GroundingDINO-T 52.5 AP. 비교: OWL-ViT-L/14 41.8.

**원인 분해**:
- DINO 의 strong base detector
- GLIP-style phrase grounding pretraining (large-scale image-caption)
- Cross-modality fusion 의 fine alignment

> 💡 **결과**: open-vocabulary detection 의 새 SOTA, Grounded-SAM 등 응용의 backbone.

### 정리 OV.4: Grounded-SAM 의 Pipeline 가치

**명제**: GroundingDINO + SAM 의 결합이 zero-shot instance segmentation 의 효과적 baseline.

**증명**: 
1. GroundingDINO: text → bounding box (zero-shot)
2. SAM (Ch7-04): box prompt → instance mask (zero-shot)

각 component 가 zero-shot 이므로 결합도 zero-shot. 학습 없이 새 class / phrase 의 instance segmentation. $\square$

> 💡 **함의**: production 에서 빠른 prototyping 가능. 정밀도 한계 있지만 zero training cost.

## 💻 구현 검증

### 실험 1: OWL-ViT Inference

```python
# pip install transformers
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import torch
from PIL import Image

processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")

img = Image.open('cat.jpg')
queries = [["a photo of a cat", "a photo of a dog", "a photo of a raccoon"]]
inputs = processor(text=queries, images=img, return_tensors='pt')
with torch.no_grad():
    outputs = model(**inputs)

# Postprocess
target_sizes = torch.tensor([img.size[::-1]])
results = processor.post_process_object_detection(outputs=outputs, threshold=0.1,
                                                    target_sizes=target_sizes)[0]
for s, l, b in zip(results['scores'], results['labels'], results['boxes']):
    print(f"{queries[0][l]}: {s:.3f} at {b.tolist()}")
```

### 실험 2: GroundingDINO Inference

```python
# pip install groundingdino-py
from groundingdino.util.inference import load_model, predict, annotate, load_image

model = load_model("groundingdino_swint.cfg", "groundingdino_swint_ogc.pth")
image_source, image = load_image("cat.jpg")

boxes, scores, phrases = predict(
    model=model,
    image=image,
    caption="cat. dog. raccoon. red car.",  # multi-class query
    box_threshold=0.35,
    text_threshold=0.25
)
print(f"Detected: {list(zip(phrases, scores.tolist()))}")
```

### 실험 3: Grounded-SAM Pipeline

```python
import torch
from segment_anything import sam_model_registry, SamPredictor

# 1. GroundingDINO 로 box 검출
# (위 실험 2 의 boxes 결과 사용)

# 2. SAM 으로 mask
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth")
predictor = SamPredictor(sam)
predictor.set_image(image_source)

masks = []
for box in boxes:
    box_np = box.cpu().numpy()
    mask, _, _ = predictor.predict(box=box_np, multimask_output=False)
    masks.append(mask[0])

# Result: text query → boxes + instance masks (zero-shot)
print(f"Generated {len(masks)} masks for phrases: {phrases}")
```

### 실험 4: CLIP Text Embedding 으로 Custom Class 학습 안 한 detector 테스트

```python
import open_clip
clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')

text_queries = ["a photo of a cat", "a photo of a dog", "a photo of a raccoon"]
text_tokens = open_clip.tokenize(text_queries)
with torch.no_grad():
    text_feat = clip_model.encode_text(text_tokens)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

# Image patch feature (e.g. from a detector backbone)
# patch_feat: (HW, d) — CLIP-aligned
# score per patch per query = cos_sim(patch_feat, text_feat[c])
# top-k patches → bounding box (heuristic)
```

## 🔗 실전 활용

| Use case | Best model |
|----------|-----------|
| Single-class zero-shot | OWL-ViT |
| Multi-class / phrase | GroundingDINO |
| Fine-grained phrase grounding | GroundingDINO |
| Custom dataset (no annotation) | Grounded-SAM 으로 pseudo-label |
| Production open-set | GroundingDINO + SAM |
| Fast prototyping | OWL-ViT |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Pretraining 의존** | CLIP / GLIP 의 large-scale | 학습 불가능 (small lab) |
| **Phrase ambiguity** | "the dog" — 여러 dog 중 어느 것? | refer expression segmentation 필요 |
| **Long phrase 약점** | 매우 긴 phrase 는 token attention 부담 | summary 가 도움 |
| **Closed-set 보다 약한 mAP (base)** | 일반 detection 에서 closed-set 모델 우위 | open-set 의 trade-off |
| **Hallucination** | 없는 object 의 false positive | confidence threshold 신중 |

## 📌 핵심 정리

| Method | 핵심 idea |
|--------|-----------|
| **CLIP** | 400M image-text contrastive pretraining |
| **OWL-ViT** | ViT-CLIP + simple per-patch box + cosine sim |
| **GLIP** | phrase grounding pretraining |
| **GroundingDINO** | DINO + cross-modality fusion |
| **Grounded-SAM** | GroundingDINO + SAM = zero-shot instance segmentation |

$$\boxed{\text{Open-Vocab: classification head} \to \text{text embedding similarity}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): 기본 CLIP 만으로 detection?

CLIP 자체는 image classification — 그대로 detection 에 쓰면?

<details>
<summary>해설</summary>

CLIP 은 image-level embedding — 한 이미지 의 single embedding. detection 에 쓰려면:
1. Image 를 grid 로 분할, 각 grid 의 CLIP feature
2. 각 grid feature 와 text 의 similarity
3. high similarity grid 를 box 로

이는 OWL-ViT 의 prequel. 단순하지만 box localization 약함 — 학습 안 한 task.

**OWL-ViT** 의 contribution: detection-specific head (box regression) 추가 + CLIP backbone fine-tune.

</details>

### 문제 2 (심화): Open-vocab 의 fundamental limit

Open-vocab 이 임의 class 를 detect 할 수 있다면 closed-set 이 obsolete?

<details>
<summary>해설</summary>

**현재 한계**:
- Open-vocab 의 base class AP 가 closed-set 보다 일관 약함 (-3 ~ -8 mAP)
- 매우 specific domain (medical, satellite) 은 CLIP 의 web-text bias 와 거리 멀어 약함
- Phrase ambiguity (e.g., "the second man from left")

**Closed-set 의 잔존 가치**:
- Production 의 specific vocabulary (e.g., 자율주행 의 30 class)
- Fine-tuning + closed-set 이 highest accuracy
- Latency 측면 closed-set 빠름

**전망 (2024-2025)**:
- Open-vocab 이 base AP 점차 향상 → closed-set 격차 좁아짐
- 결국 hybrid (base 는 closed, novel 은 open) 가 production default

</details>

### 문제 3 (논문 비평): GroundingDINO 의 multi-modal 의 진정한 가치

GroundingDINO 가 OWL-ViT 보다 +10 AP — 진짜 cross-modality fusion 덕분인가?

<details>
<summary>해설</summary>

**GroundingDINO 의 우위 cause 분해**:
1. Backbone: Swin-T (vs ViT-B) — +3 AP
2. DINO base detector (denoising + mixed query) — +3 AP
3. GLIP-style large-scale phrase grounding pretraining — +5 AP
4. Cross-modality fusion (architectural) — +1-2 AP

**Cross-modality fusion 만의 contribution 은 작은 편**. 더 큰 영향은:
- DINO base 의 강함
- Pretraining scale (GLIP 의 27M phrase grounding pair)

**Lesson**: open-vocab 의 progress 는 architecture + pretraining + base detector 의 결합. Cross-modality fusion 만으로는 한계.

**전망**: pretraining scale 이 main driver — CLIP-style billion-scale image-text 가 핵심.

</details>

---

<div align="center">

[◀ 이전](./02-open-images-lvis.md) | [📚 README](../README.md) | [다음 ▶](./04-domain-adaptation.md)

</div>
