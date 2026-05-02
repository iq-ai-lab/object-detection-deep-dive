# 02. 3D Object Detection — LiDAR · BEV · Multi-Modal

## 🎯 핵심 질문

- 2D detection 이 (x, y, w, h) 인 반면 3D 는 (x, y, z, w, h, l, yaw, pitch, roll) — 7-dim 의 본질적 어려움?
- LiDAR point cloud 가 (3) sparse, (2) unordered, (3) variable count — 어떤 challenges 를 만들고 PointNet, VoxelNet, PointPillars 가 어떻게 해결하는가?
- BEV (Bird's Eye View) representation 이 multi-modal fusion 의 unifying canvas 가 된 이유는?
- Camera-only 3D detection (FCOS3D, BEVFormer) 가 왜 도전적이고, multi-view geometry 의 활용은?
- KITTI / nuScenes / Waymo / Argoverse 의 차이와 자율주행 detection benchmark 의 진화?

## 🔍 왜 3D Detection 이 별도 Sub-Field 인가

자율주행, robotics, AR/VR 의 핵심 — **3D 공간 의 object 위치, size, orientation 추정**. 2D detection 의 7→9 dim output, sparse point cloud, multi-modal sensor (camera + LiDAR + radar), real-time + safety-critical 요구가 결합. 이 챕터는 LiDAR-based, camera-based, fusion-based 의 세 main approaches 를 정리하고, KITTI 부터 nuScenes 까지의 benchmark 진화를 추적.

## 📐 수학적 선행 조건

- **Point cloud**: $P = \{p_i \in \mathbb{R}^3\}$ — unordered set
- **Voxelization**: 3D 공간을 grid 로 quantize
- **Camera-LiDAR calibration**: image plane ↔ 3D point projection
- **Bird's Eye View**: top-down projection, 위치만 (x, y) 로 환원

## 📖 직관적 이해

```
3D Box 표현:

  2D box: (x1, y1, x2, y2)  ← 4 dim
  
  3D box: (cx, cy, cz,       ← 중심
           w, h, l,           ← 너비, 높이, 길이
           yaw, [pitch, roll]) ← 회전 (보통 yaw 만)
  
  → 7 dim (yaw only) 또는 9 dim (full rotation)

LiDAR Point Cloud:

  ●     ●   ●●●
   ●   ● ●●●●●●●  ← Point set, 각 점 (x, y, z, intensity)
  ●●●  ● ● ● ●  ●  
  ●●  ●  ●●● ●●   100k+ points / scan
   ●●     ● ●     unordered, sparse
  
  Permutation invariance:
    f(p1, p2, p3) = f(p2, p3, p1) — 입력 순서 무관

PointNet (Qi 2017) — Permutation-Invariant Encoder:

  P = {p1, ..., pN}
    ↓ shared MLP per point
  {h1, ..., hN}
    ↓ max-pool over N
  global feature ∈ ℝ^d  ← permutation invariant!

VoxelNet / SECOND — Voxelization:

  3D 공간을 voxel grid 로 분할
  각 voxel 안의 points 를 PointNet-like encoder 로 → voxel feature
  3D conv (또는 sparse 3D conv) 로 detection
  
  Cost: 3D conv 비효율 → SECOND 의 sparse conv 가 가속

PointPillars (Lang 2019) — Vertical Pillar:

  Pillar = (x, y) grid 의 vertical column (z 무한)
  각 pillar 의 points 를 PointNet 으로 encode
  → 2D pseudo-image (B × C × Y × X)
  → 2D conv 로 detection (FAST!)
  
  3D conv 회피 — 60+ FPS 가능

BEV (Bird's Eye View) Representation:

  Top-down view (z 압축):
    
        y
        ┃
        ┃     ┌─┐  ← car (3D box 의 BEV projection)
        ┃     └─┘
        ┃   ┌──┐
        ┃   │  │  ← truck
        ┃   └──┘
        ┃          ┌─┐  ← pedestrian
        ┃          └─┘
        ┗━━━━━━━━━━━━━━━ x
   
   장점:
   - 수직 차원 (z) 압축 — autonomous 의 ground assumption
   - Camera + LiDAR + radar 의 unified canvas
   - 2D detection 의 직접 transfer

Multi-Modal Fusion:

  Camera (multi-view, e.g., 6 camera 360°)
    ↓ 2D detection or feature
  LiDAR (point cloud)
    ↓ 3D feature
  
  Fusion (BEV space 에서):
    - Early: raw input concat
    - Mid: feature-level fusion (BEVFusion)
    - Late: 별도 detection 후 NMS-like merge
```

**비유**: 2D detection 이 "사진 속 사물 찾기" 라면, 3D detection 은 "방 안에 있는 사물의 위치, 크기, 방향" 까지. LiDAR 는 "거리 측정 자", camera 는 "색깔/모양 판독", 둘 다 결합해야 정확.

## ✏️ 엄밀한 정의

### 정의 3D.1: 3D Bounding Box

$$b_{3D} = (c_x, c_y, c_z, w, h, l, \theta)$$

- $(c_x, c_y, c_z)$: 중심 (LiDAR coord 또는 ego coord)
- $(w, h, l)$: 너비, 높이, 길이
- $\theta$: yaw angle (Y-axis 회전)

자율주행 시 pitch, roll 보통 무시 (지면 평행 가정).

### 정의 3D.2: 3D IoU

두 3D box 의 IoU 계산:
$$\text{IoU}_{3D}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

부피 계산. axis-aligned 가 아니므로 polygon intersection 알고리즘 필요 (Sutherland-Hodgman).

**BEV IoU**: ground plane 으로 projection 한 2D IoU — 자주 사용.

### 정의 3D.3: PointNet Encoder

input $P = \{p_i\}_{i=1}^N \in \mathbb{R}^{N \times d}$:
$$h_i = \text{MLP}(p_i)$$
$$f = \text{MaxPool}_{i}(h_i)$$

$f$ 는 permutation invariant. T-Net (transformation prediction) 으로 rotation invariance 도 추가 가능.

### 정의 3D.4: VoxelNet Pipeline (Zhou 2018)

1. **Voxel grid**: 3D 공간을 $V_x \times V_y \times V_z$ voxel 로 분할
2. **VFE (Voxel Feature Encoding)**: 각 voxel 안 points 를 PointNet 으로 → voxel feature
3. **3D Conv**: voxel grid 위 3D conv backbone
4. **Detection head**: 2D detection (BEV) + height regression

### 정의 3D.5: PointPillars (Lang 2019)

VoxelNet 의 efficient version:
1. **Pillar**: $(x, y)$ grid 의 vertical pillar — z dim 무한
2. **Pillar feature**: 각 pillar 의 points → PointNet
3. **Pseudo-image**: $C \times Y \times X$ — 2D conv-friendly
4. **2D Backbone + Detection**: SSD / YOLO style

3D conv 회피 → 60+ FPS.

### 정의 3D.6: BEVFormer (Li 2022) — Camera-Only BEV

multi-view image (6 camera, surround-view):
1. ResNet backbone per view → 2D feature
2. BEV query (learnable, per BEV grid cell)
3. Spatial cross-attention: BEV query → 2D image feature (calibration 으로)
4. Temporal self-attention: previous BEV → current BEV (motion 활용)
5. BEV feature 위 3D detection head

### 정의 3D.7: nuScenes Detection Score (NDS)

$$\text{NDS} = \frac{1}{10}[5 \cdot \text{mAP} + \sum_{m \in \{ATE, ASE, AOE, AVE, AAE\}} (1 - \min(1, m))]$$

- ATE: avg translation error
- ASE: avg scale error
- AOE: avg orientation error
- AVE: avg velocity error
- AAE: avg attribute error

NDS 는 mAP 외에 detection quality 의 다양한 측면 통합.

## 🔬 정리와 증명

### 정리 3D.1: PointNet 의 Permutation Invariance

**명제**: $f(\{p_1, \ldots, p_N\}) = f(\{p_{\sigma(1)}, \ldots, p_{\sigma(N)}\})$ for any permutation $\sigma$.

**증명**: shared MLP 가 각 point 독립 적용. max-pool 은 permutation invariant operation. composition 도 permutation invariant. $\square$

> 💡 **함의**: PointNet 이 unordered set 에 자연 적용. 2D image 의 conv 가 spatial order 를 가정 — 이 차이가 point cloud 의 architectural 도전.

### 정리 3D.2: BEV Representation 의 Multi-Modal Suitability

**명제**: BEV 가 camera + LiDAR + radar 의 fusion 의 natural canvas.

**증명 (정성)**:
- LiDAR: 직접 BEV 가능 (z-axis 압축)
- Camera: depth 추정 후 BEV projection
- Radar: 자연스러운 BEV (radar 는 ground plane 측정)

같은 BEV grid 에 모든 modality feature 가 정렬 → element-wise / attention fusion 가능. 다른 representation (camera 의 perspective, LiDAR 의 spherical) 은 calibration 의 정확도 의존.

> 💡 **결과**: BEVFusion (Liu 2022), CenterFusion 등 modern multi-modal 의 default.

### 정리 3D.3: PointPillars 의 Trade-off

**명제**: PointPillars 가 VoxelNet 보다 빠름 + 약간 정확도 손실.

**증명 (paper)**: KITTI bird-view AP:
- VoxelNet: 89.4
- SECOND: 87.4 (sparse 3D conv)
- PointPillars: 88.4

inference: VoxelNet 4 FPS, SECOND 20 FPS, PointPillars 62 FPS.

trade-off: PointPillars 의 vertical pillar 가 z-axis 정보 일부 손실 — 그러나 자율주행 의 ground-aware setting 에 적합. $\square$

> 💡 **결과**: PointPillars 가 production 의 default — speed 와 accuracy 의 sweet spot.

### 정리 3D.4: Camera-Only 3D Detection 의 어려움

**명제**: monocular camera 만으로 3D detection 은 ill-posed (depth 모호성).

**증명**: 2D image 의 (u, v) 픽셀이 3D ray 에 대응 — depth $z$ 가 free parameter. 같은 2D box 가 다른 3D box (다른 distance) 일 수 있음.

해결:
- Multi-view (BEVFormer): 두 camera 의 disparity → depth
- Temporal (motion stereo): consecutive frame 간 motion → depth
- Geometric prior: 자동차의 표준 size, ground assumption
- Learning-based depth: 단안 depth model

KITTI monocular 3D AP ~10–15 (LiDAR 의 80+ 와 큰 격차). $\square$

> 💡 **결과**: camera-only 가 academic interest 강하지만 production 은 LiDAR 또는 fusion 우위.

## 💻 구현 검증

### 실험 1: PointNet 단순 구현

```python
import torch, torch.nn as nn

class PointNet(nn.Module):
    def __init__(self, d_in=3, d_out=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, d_out)
        )
    def forward(self, points):
        # points: (B, N, d_in)
        h = self.mlp(points)        # (B, N, d_out)
        return h.max(dim=1).values  # (B, d_out) — permutation invariant

pn = PointNet()
points = torch.randn(2, 100, 3)
print(pn(points).shape)  # (2, 128)
# Permutation invariance test
shuffled = points[:, torch.randperm(100)]
print(torch.allclose(pn(points), pn(shuffled), atol=1e-5))  # True
```

### 실험 2: PointPillars Skeleton

```python
def pillarize(points, x_range, y_range, voxel_size, max_points=32):
    """
    points: (N, 4) — (x, y, z, intensity)
    return: pillars (P, max_points, 4), pillar_indices (P, 2) — (y, x)
    """
    x_min, x_max = x_range; y_min, y_max = y_range
    px = ((points[:, 0] - x_min) / voxel_size).long()
    py = ((points[:, 1] - y_min) / voxel_size).long()
    valid = (px >= 0) & (px < int((x_max-x_min)/voxel_size)) \
          & (py >= 0) & (py < int((y_max-y_min)/voxel_size))
    points = points[valid]; px = px[valid]; py = py[valid]
    pillar_id = py * 1000 + px
    unique_ids = pillar_id.unique()
    # 각 pillar 의 max_points 추출 (단순화)
    pillars, indices = [], []
    for uid in unique_ids:
        pts = points[pillar_id == uid][:max_points]
        if pts.size(0) < max_points:
            pad = torch.zeros(max_points - pts.size(0), 4)
            pts = torch.cat([pts, pad], 0)
        pillars.append(pts)
        indices.append([uid // 1000, uid % 1000])
    return torch.stack(pillars), torch.tensor(indices)

# Toy
points = torch.rand(1000, 4) * torch.tensor([100., 100., 5., 1.])
pillars, idx = pillarize(points, (-50, 50), (-50, 50), voxel_size=0.16)
print(f"Pillars: {pillars.shape}, Indices: {idx.shape}")
```

### 실험 3: 3D IoU (BEV) 계산

```python
import shapely.geometry as sg

def bev_iou(box1, box2):
    """box: (cx, cy, w, l, yaw)"""
    def to_polygon(b):
        cx, cy, w, l, yaw = b
        # 4 corner
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        corners = []
        for sx, sy in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
            x = cx + sx * w/2 * cos - sy * l/2 * sin
            y = cy + sx * w/2 * sin + sy * l/2 * cos
            corners.append((x.item(), y.item()))
        return sg.Polygon(corners)
    p1 = to_polygon(box1); p2 = to_polygon(box2)
    inter = p1.intersection(p2).area
    union = p1.union(p2).area
    return inter / union if union > 0 else 0

import torch
b1 = torch.tensor([0., 0., 4., 2., 0.])
b2 = torch.tensor([1., 0., 4., 2., 0.])
print(f"BEV IoU: {bev_iou(b1, b2):.3f}")
```

### 실험 4: BEVFormer 의 Spatial Cross-Attention 단순 구현

```python
def spatial_cross_attention(bev_query, image_features, calibrations):
    """
    bev_query: (B, H_bev*W_bev, d) — BEV grid cells
    image_features: list of (B, C, H_img, W_img) for each camera
    calibrations: per-camera projection matrices (3D BEV → 2D image)
    """
    # 각 BEV cell 의 3D 위치 (z 는 multiple height)
    # 각 camera 로 project → image coord
    # bilinear sampling → image feature
    # attention 으로 aggregate
    # (구현은 복잡 — paper code 참조)
    pass
```

## 🔗 실전 활용

| Approach | 대표 model | 용도 |
|----------|-----------|------|
| **LiDAR-only** | PointPillars, CenterPoint | 자율주행 (high accuracy) |
| **Camera-only** | BEVFormer, FCOS3D | low-cost autonomous (Tesla) |
| **Multi-modal fusion** | BEVFusion, TransFusion | SOTA (Waymo, Cruise) |
| **Indoor 3D** | Frustum PointNet | indoor robot |
| **Outdoor benchmark** | KITTI / nuScenes / Waymo | research |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **LiDAR sparsity** | 거리 따라 point density 감소 | far object 검출 약 |
| **Camera depth ambiguity** | monocular ill-posed | multi-view 또는 LiDAR fusion |
| **Calibration error** | 센서 간 정렬 부정확 시 fusion 손해 | online calibration |
| **Real-time 요구** | 자율주행 ≥ 10 Hz | PointPillars 등 efficient 필수 |
| **Domain shift** | 날씨, 시간대, 도시 차이 | 각 dataset 별 도메인 차이 큼 |

## 📌 핵심 정리

| Method | Key |
|--------|-----|
| **PointNet** | permutation-invariant point set encoder |
| **VoxelNet / SECOND** | 3D voxel + sparse 3D conv |
| **PointPillars** | 2D pseudo-image, 60+ FPS |
| **CenterPoint** | keypoint-based 3D detection |
| **BEVFormer** | camera-only BEV with cross-attention |
| **BEVFusion** | LiDAR + camera in BEV space |

$$\boxed{\text{3D box: } (c_x, c_y, c_z, w, h, l, \theta) \text{ — 7 dim (yaw only)}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): Voxel size 선택의 trade-off

작은 voxel (0.05m) vs 큰 voxel (0.2m) 의 영향?

<details>
<summary>해설</summary>

**작은 voxel (0.05m)**:
- More fine spatial detail
- Voxel 수 폭증 → memory & compute 큼
- Sparse: 대부분 voxel empty → sparse conv 필수

**큰 voxel (0.2m)**:
- Fast, memory efficient
- Spatial detail 손실 → small object (보행자) 약점
- 자동차 detection 은 충분, 보행자는 약

**Production**: 0.1–0.16m 가 trade-off sweet spot. small object 는 dual-resolution 또는 추가 head.

</details>

### 문제 2 (심화): BEV vs Range View vs Voxel

3D detection 의 representation 선택?

<details>
<summary>해설</summary>

**BEV**: top-down 2D, ground assumption. 자율주행 friendly. 그러나 height 정보 손실.

**Range View**: spherical projection (LiDAR 의 native format). dense, 그러나 perspective distortion.

**Voxel**: 3D direct. accurate, 그러나 sparse / large.

**Trade-off**:
- BEV: 자율주행 표준 (PointPillars, CenterPoint)
- Range View: efficient 빠르지만 accuracy 손실
- Voxel: high accuracy, slow
- Hybrid: PV-RCNN (point + voxel)

**Modern**: BEV 가 dominant — multi-modal fusion 의 unifying canvas.

</details>

### 문제 3 (논문 비평): Tesla 의 camera-only 가 정말 가능한가?

LiDAR 우월성 명백한데 Tesla 의 camera-only 전략 의 정당성?

<details>
<summary>해설</summary>

**Camera-only 의 장점**:
- Cost (LiDAR ~$10k vs camera $100s)
- Solid-state (no moving parts)
- 인간이 vision 만으로 운전 가능 → "이론적" 충분

**한계**:
- Depth ambiguity → adverse weather, lighting 에 약
- Multi-view 필수 (single camera 부족)
- Far object detection 약

**Tesla 의 approach**:
- 8 camera surround
- Massive data scale (수억 km 의 fleet driving)
- HydraNet, occupancy network

**Waymo / Cruise approach**:
- LiDAR + camera + radar fusion
- Higher-cost, higher-accuracy

**현실 (2024-2025)**:
- Camera-only: cost-conscious, 일부 condition limit 가능
- Multi-modal: safety-critical, level 4-5 자율주행
- 둘 다 진화 중, single winner 아직 미정

**전망**: camera-only 가 점차 정확도 향상 (Foundation model + scale data), 그러나 LiDAR 도 가격 하락 → 결국 hybrid 가 mainstream 가능.

</details>

---

<div align="center">

[◀ 이전](./01-video-tracking.md) | [📚 README](../README.md) | [다음 ▶](./03-panoptic-mask2former.md)

</div>
