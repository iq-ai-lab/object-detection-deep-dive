# 01. Video Object Detection 과 MOT (Multi-Object Tracking)

## 🎯 핵심 질문

- Single-frame detection 을 video 에 그대로 적용 시 어떤 issue (temporal flicker, ID switch, occlusion) 가 발생하는가?
- Tracking-by-detection 의 SORT (Bewley 2016): Kalman filter (constant velocity) + Hungarian assignment — 정확한 algorithm 은?
- DeepSORT 의 ReID feature 가 어떻게 ID switch 를 줄이는가?
- ByteTrack (Zhang 2022) 의 high+low confidence detection 두 단계 매칭이 occluded object 회복에 어떤 mechanism 인가?
- Tracking metrics: MOTA, IDF1, HOTA — 각각의 정확한 의미와 어떤 aspect 측정?

## 🔍 왜 Video Detection 이 별도 Problem 인가

Single-frame detector (YOLO, DETR) 를 video frame 마다 적용하면 **temporal consistency 부재** — 같은 object 의 ID 가 frame 마다 바뀜, motion blur 시 detection 손실, occluded object 의 회복 불가능. MOT (Multi-Object Tracking) 은 detection 에 **temporal association** 을 추가 — object 의 trajectory 추적. 자율주행, surveillance, sports analytics 의 핵심 component.

## 📐 수학적 선행 조건

- **Kalman filter** (state estimation, Kalman 1960)
- **Hungarian matching** (Ch5-02)
- **IoU** (Ch1-02)
- **ReID embedding**: instance discrimination feature

## 📖 직관적 이해

```
Tracking-by-Detection Pipeline:

  Frame_t:                      Frame_{t+1}:
  ┌─────────┐                   ┌─────────┐
  │  ┌──┐   │                   │   ┌──┐  │
  │  │D1│   │  detector          │   │D1'│ │  detector
  │  └──┘   │ ───►              │   └──┘  │ ───►
  │ ┌──┐    │                   │  ┌──┐   │
  │ │D2│    │                   │  │D2'│  │
  │ └──┘    │                   │  └──┘   │
  └─────────┘                   └─────────┘
       │                              │
       │     Association by:          │
       │     - IoU (SORT)             │
       │     - IoU + ReID (DeepSORT)  │
       │     - 2-pass (ByteTrack)     │
       │                              │
       ▼                              ▼
   Track 1: D1 → D1'  ID 일관 유지
   Track 2: D2 → D2'

SORT — Kalman + Hungarian:

  State: x = [cx, cy, s, r, dx, dy, ds]
    cx, cy: center
    s: scale (area)
    r: aspect ratio
    dx, dy, ds: velocity
  
  Predict (motion model, constant velocity):
    x_t = F · x_{t-1}     ← linear state transition
  
  Update (with new detection):
    Kalman gain K
    x_t ← x_predict + K · (z - H · x_predict)
  
  Association: predicted state vs new detection (Hungarian on IoU)

DeepSORT 의 ReID 추가:

  Re-identification feature:
    각 detection 의 image patch → CNN → embedding (128-d)
    같은 object 의 frame 별 embedding 이 비슷
  
  Cost matrix: λ · (1 - IoU) + (1-λ) · cosine_dist(emb_t, emb_{t-1})
  
  Occlusion 시 IoU drop → ReID 만으로 매칭 가능
  Long-term tracking (60+ frame) 의 ID 보존 향상

ByteTrack — Two-Pass Association:

  Detection threshold:
    high (0.5): confident
    low (0.1): tentative
  
  Step 1: high detection 만 사용 → 기존 track 과 매칭
  Step 2: low detection + 매칭 안 된 track → 두 번째 매칭
  
  → 가려져 confidence 낮아진 detection 도 회복
  → 단순하면서 SOTA — MOTA 의 큰 향상
```

**비유**: 운전 중 다른 차들 추적 — single-frame 은 한 순간 사진 찍고 "1번, 2번 차" 라벨 붙이기, MOT 는 차들이 어떻게 움직이는지 (Kalman) + 어떻게 생겼는지 (ReID) 기억해서 일관 ID 유지.

## ✏️ 엄밀한 정의

### 정의 VT.1: MOT Task

video frame sequence $\{I_t\}_{t=1}^T$. 각 frame 의 detection $D_t = \{(b_i^t, c_i^t, s_i^t)\}$.

**Goal**: trajectories $\mathcal{T} = \{T_k\}$, 각 $T_k = \{(t, b_t, c_t)\}$ — 같은 ID 의 frame 별 box.

### 정의 VT.2: Kalman Filter (constant velocity)

state $x \in \mathbb{R}^7$: $(c_x, c_y, s, r, \dot c_x, \dot c_y, \dot s)$ where $s = wh$ (area), $r = w/h$.

**Transition** $F$:
$$x_t = F x_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, Q)$$
$F$ 의 위 4×4 block 은 identity, 우측 대각 위치에 $\Delta t$ (velocity term).

**Observation** $H$: state → detection 의 (cx, cy, s, r).
$$z_t = H x_t + v_t, \quad v_t \sim \mathcal{N}(0, R)$$

**Update**: standard Kalman update.

### 정의 VT.3: SORT Algorithm

```
Initialize: tracks T = ∅, next_id = 1
For frame t:
    Predict: 모든 track 의 Kalman state 예측
    Detect: D_t (current frame)
    Cost matrix: 1 - IoU(predicted_box, detection_box)
    Hungarian matching with threshold (e.g., IoU > 0.3)
    Update: matched 의 Kalman state update
    Add new tracks: unmatched detection
    Delete: 일정 frame 이상 unmatched track
```

### 정의 VT.4: DeepSORT (Wojke 2017)

SORT + ReID embedding:
- 각 detection 의 image patch → ReID CNN (~128-d)
- Track 의 평균 embedding vs detection embedding 의 cosine distance
- Cost = $\lambda \cdot (1 - \text{IoU}) + (1 - \lambda) \cdot d_{\cos}$, $\lambda = 0.98$

### 정의 VT.5: ByteTrack Two-Pass

1. **Step 1**: high-confidence detection ($\geq 0.5$) → match with existing tracks
2. **Step 2**: low-confidence detection ($\geq 0.1$) + unmatched tracks → second match (more lenient IoU threshold)

핵심: low-confidence detection 도 활용 — occlusion / motion blur 의 회복.

### 정의 VT.6: MOTA, IDF1, HOTA Metrics

**MOTA** (Multi-Object Tracking Accuracy):
$$\text{MOTA} = 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t \text{GT}_t}$$

IDSW: ID switch.

**IDF1**: ID 일관성 평가:
$$\text{IDF1} = \frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$$

**HOTA** (Higher Order Tracking Accuracy, Luiten 2020):
$$\text{HOTA} = \sqrt{\text{DetA} \cdot \text{AssA}}$$

DetA: detection accuracy. AssA: association accuracy. 둘의 geometric mean — balanced metric.

## 🔬 정리와 증명

### 정리 VT.1: Kalman Filter 의 Optimality (Linear Gaussian)

**명제**: state evolution 이 linear, noise 가 Gaussian 이면 Kalman filter 는 minimum variance unbiased estimator.

**증명 (간략)**: linear Gaussian 가정 하에 posterior $p(x_t | z_{1:t})$ 도 Gaussian. Kalman gain 이 정확히 conditional Gaussian 의 mean update. Bayesian inference 의 closed-form. $\square$

> 💡 **함의**: tracking 의 noise / motion 이 nonlinear (e.g., 갑작스런 방향 변경) 시 Kalman 의 가정 깨짐 → particle filter, EKF 등 alternative.

### 정리 VT.2: ByteTrack 의 ID Switch 감소

**명제**: ByteTrack 의 two-pass association 이 occluded object 의 ID 일관성을 향상.

**증명 (실험)**: MOT17 benchmark — IDF1:
- SORT: 50.0
- DeepSORT: 62.2 (ReID 효과)
- ByteTrack: 77.3 (low-confidence 회복)

low-confidence detection 이 occluded object 의 weak signal 을 보존 → tracking 끊김 회피. $\square$

> 💡 **결과**: ByteTrack 의 simplicity + effectiveness → MOT 의 standard baseline.

### 정리 VT.3: HOTA 가 MOTA / IDF1 보다 informative

**명제**: HOTA 는 detection + association 을 동시 측정 — single number 로 비교.

**증명 (정성)**:
- MOTA: detection error 와 association error 가 sum — 어느 component 가 약한지 불분명
- IDF1: association 만, detection accuracy 무시
- HOTA: $\sqrt{\text{DetA} \cdot \text{AssA}}$ — 두 component 의 geometric mean, 한 쪽이 약하면 전체 약함 명시

따라서 model 의 strength/weakness 진단에 HOTA 가 더 informative. $\square$

> 💡 **함의**: 2020 이후 MOT challenge 의 main metric 이 HOTA. paper 비교 시 HOTA 최우선.

### 정리 VT.4: Tracking 의 Detection Quality Dependence

**명제**: tracker 성능의 90%+ 는 underlying detector 의 quality 에 의존.

**증명**: 같은 ByteTrack tracker 위에서:
- YOLOv8 detector: IDF1 75
- YOLOX detector: IDF1 77
- StrongTrack detector: IDF1 80

→ tracker algorithm 차이는 ~3, detector 차이는 ~5+. detector 가 main contributor.

> 💡 **함의**: tracking research 가 detector 발전의 함수. 좋은 detector + 단순 tracker 가 복잡한 tracker 보다 우위.

## 💻 구현 검증

### 실험 1: SORT 알고리즘 단순 구현

```python
import torch
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

class Track:
    def __init__(self, bbox, track_id):
        self.id = track_id
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # F, H, P, Q, R 초기화
        self.kf.x[:4] = self._bbox_to_z(bbox)
        self.age = 0
    def predict(self):
        self.kf.predict()
        self.age += 1
        return self._x_to_bbox(self.kf.x)
    def update(self, bbox):
        self.kf.update(self._bbox_to_z(bbox))
        self.age = 0
    def _bbox_to_z(self, b):  # xyxy → cx, cy, s, r
        cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
        s = (b[2]-b[0])*(b[3]-b[1]); r = (b[2]-b[0])/(b[3]-b[1])
        return np.array([cx, cy, s, r]).reshape(4, 1)
    def _x_to_bbox(self, x):
        cx, cy, s, r = x[:4].flatten()
        w = np.sqrt(s * r); h = s / w
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

def sort_step(tracks, detections, iou_thresh=0.3):
    predictions = [t.predict() for t in tracks]
    if not tracks:
        # 모두 new track
        for d in detections:
            tracks.append(Track(d, len(tracks)))
        return tracks
    # IoU cost matrix
    from torchvision.ops import box_iou
    cost = -box_iou(torch.tensor(predictions), torch.tensor(detections)).numpy()
    row, col = linear_sum_assignment(cost)
    matched = [(r, c) for r, c in zip(row, col) if -cost[r, c] >= iou_thresh]
    matched_tracks = set([r for r, c in matched])
    matched_dets = set([c for r, c in matched])
    # Update matched
    for r, c in matched:
        tracks[r].update(detections[c])
    # New tracks for unmatched detections
    for c in range(len(detections)):
        if c not in matched_dets:
            tracks.append(Track(detections[c], len(tracks)))
    # Delete old tracks
    tracks = [t for t in tracks if t.age < 30]
    return tracks
```

### 실험 2: ByteTrack 의 Two-Pass

```python
def bytetrack_step(tracks, detections, scores, high_thresh=0.5, low_thresh=0.1):
    high_dets = [d for d, s in zip(detections, scores) if s >= high_thresh]
    low_dets = [d for d, s in zip(detections, scores)
                if low_thresh <= s < high_thresh]
    
    # Step 1: high-confidence + Hungarian
    tracks_remaining, matched_high = associate(tracks, high_dets, iou_thresh=0.5)
    
    # Step 2: unmatched tracks + low-confidence
    tracks_after, matched_low = associate(tracks_remaining, low_dets, iou_thresh=0.5)
    
    # Step 3: unmatched high → new track
    for d in unmatched_high:
        tracks.append(Track(d, ...))
    
    return tracks
```

### 실험 3: ReID Feature 사용 (DeepSORT)

```python
import torch.nn as nn
from torchvision.models import resnet50

class ReIDNet(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        backbone = resnet50(pretrained=True)
        self.feat = nn.Sequential(*list(backbone.children())[:-1])
        self.head = nn.Linear(2048, emb_dim)
    def forward(self, x):
        return self.head(self.feat(x).flatten(1))

reid = ReIDNet().eval()
# 각 detection patch → embedding
# track 의 평균 embedding 과 cosine similarity 로 매칭 cost 계산
def reid_cost(track_emb, det_emb):
    return 1 - (track_emb @ det_emb.T) / (track_emb.norm() * det_emb.norm(dim=1))
```

### 실험 4: HOTA Metric 손 계산

```python
def compute_hota(tp, fp, fn, idtp, idfp, idfn):
    """
    tp, fp, fn: detection level
    idtp, idfp, idfn: identity level (matching across frames)
    """
    det_a = tp / max(tp + fp + fn, 1)
    ass_a = idtp / max(idtp + idfp + idfn, 1)
    return (det_a * ass_a) ** 0.5

# Example
print(f"HOTA: {compute_hota(100, 10, 5, 95, 5, 10):.4f}")
```

## 🔗 실전 활용

| Application | Tracker |
|-------------|---------|
| Real-time MOT | ByteTrack |
| Surveillance | DeepSORT (ReID 필요) |
| Sports analytics | StrongSORT (ReID + Kalman) |
| Autonomous driving | OC-SORT (occlusion 강화) |
| 3D tracking | AB3DMOT (3D Kalman) |
| Long-term re-identification | TransTrack (Transformer) |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Linear Gaussian motion** | Kalman 의 가정 | 갑작스런 방향 변경 시 부정확 |
| **Constant velocity** | 가속도 무시 | 자율주행의 brake 시 약 |
| **IoU 매칭** | 빠른 motion 시 frame 간 box 겹치지 않음 | larger IoU threshold 또는 ReID |
| **ID consistency 의 long-term** | 30 frame 이상 occlusion 시 끊김 | global trajectory association |
| **Crowded scene** | 가까운 두 object 의 ReID 혼동 | 정밀한 ReID feature 필수 |

## 📌 핵심 정리

| Method | 핵심 |
|--------|------|
| **SORT** | Kalman + IoU + Hungarian |
| **DeepSORT** | + ReID embedding |
| **ByteTrack** | high + low confidence two-pass |
| **OC-SORT** | observation-centric (no Kalman drift) |
| **TransTrack** | Transformer 기반 |

$$\boxed{\text{HOTA} = \sqrt{\text{DetA} \cdot \text{AssA}}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): Kalman filter 의 motion model 단순함

constant velocity 가정. real-world 의 nonlinear motion (회전, 가속) 처리?

<details>
<summary>해설</summary>

**한계**: 갑작스런 방향 변경 시 Kalman 의 prediction 이 wrong → matching fail → ID switch.

**해결**:
- **Extended Kalman Filter (EKF)**: 비선형 motion 의 1st order approximation
- **Particle filter**: nonparametric, 임의 distribution
- **Constant acceleration**: state 9-d (위치 + 속도 + 가속도)
- **Learning-based motion**: LSTM 으로 motion 학습 (StrongSORT)

**Production**: Constant velocity 가 baseline 으로 충분, 특수 case 만 advanced.

</details>

### 문제 2 (심화): ID Switch 의 통계적 해석

ByteTrack 이 IDF1 +15 향상. 어떤 종류 의 ID switch 를 줄이는가?

<details>
<summary>해설</summary>

**ID Switch 의 cause**:
1. **Detection failure**: 한 frame 에서 GT 미검출 → track 끊김 (다음 frame 에서 새 ID)
2. **Confusion**: 가까운 두 object 의 box 가 서로 매칭됨
3. **Occlusion**: 다른 object 에 가려져 detection 약해짐

**ByteTrack 의 효과**:
- (3) 에 가장 강함: low-confidence detection 도 활용 → occluded 가 weak signal 로 회복
- (1) 도 효과: confidence threshold 낮춰 detection 누락 줄임
- (2) 는 IoU + score 만으로는 한계 — ReID 추가 필요

**MOT17 의 분석**: ByteTrack 의 ID switch 감소 의 70% 가 occlusion case.

</details>

### 문제 3 (논문 비평): Tracking 의 future direction

Kalman + Hungarian 의 prequel framework — 새 paradigm 이 가능한가?

<details>
<summary>해설</summary>

**새 시도**:
- **Transformer-based** (TransTrack, MOTR): query 가 object 의 trajectory — frame 간 propagate
- **End-to-end**: detection + tracking 하나의 model (DETR 의 시간 확장)
- **Foundation model**: SAM2 (Segment Anything 2) — video segmentation 통합

**현재 상태 (2024-2025)**:
- Production: ByteTrack 등 simple tracker 가 여전히 baseline
- Academic: Transformer-based 가 SOTA, 그러나 production 까지는 미진입
- 향후: SAM2 같은 foundation 이 game changer 가능

**전망**: 5 년 안에 video foundation model 이 단일 framework 으로 detection + tracking + segmentation 통합. ByteTrack 류 의 modular pipeline 은 historical.

</details>

---

<div align="center">

[◀ 이전](../ch6-eval-dataset/04-domain-adaptation.md) | [📚 README](../README.md) | [다음 ▶](./02-3d-detection.md)

</div>
