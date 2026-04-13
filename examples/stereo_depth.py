"""
스테레오 깊이 추정 예제
========================
합성 스테레오 이미지 쌍(좌.우)을 생성하고,
StereoBM / StereoSGBM 알고리즘으로 시차 맵(Disparity Map)을
계산한 뒤 깊이 맵(Depth Map)으로 컬러 시각화합니다.

핵심 개념:
  - 시차(Disparity) d = x_L - x_R  (수평 픽셀 차이)
  - 깊이(Depth)    Z = f.B / d      (f: 초점거리, B: 기준선 거리)
  - 합성 장면: 거리가 다른 구체.평면을 렌더링하여 명확한 깊이 차이 생성

주요 단계:
  1. 좌.우 카메라에서 바라본 합성 장면 이미지 쌍 생성
  2. StereoBM으로 빠른 시차 맵 계산
  3. StereoSGBM으로 고품질 시차 맵 계산
  4. 깊이 맵 컬러 시각화 (COLORMAP_TURBO)

결과 파일: output/stereo_depth_result.png
"""

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib.pyplot as plt


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
IMG_H, IMG_W = 480, 640
FOCAL_LEN  = 600.0   # 픽셀 단위 가상 초점 거리
BASELINE   = 0.12    # 미터 단위 기준선 거리


# -- 합성 스테레오 장면 생성 -----------------------------------------------------

def render_scene(shift_x: int = 0) -> np.ndarray:
    """
    수평으로 shift_x 픽셀만큼 이동된 시점에서의 장면을 렌더링합니다.
    shift_x=0 -> 좌안(Left), shift_x=d -> 우안(Right, 시차 d)
    """
    img = np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    # 배경 그라데이션 (가장 먼 평면)
    for col in range(IMG_W):
        img[:, col] = int(40 + 20 * col / IMG_W)

    # 중간 거리 평면: 밝은 직사각형 (시차 약 12px)
    d_mid = 12
    x0 = 80  + shift_x * d_mid // 20
    x1 = 560 + shift_x * d_mid // 20
    cv2.rectangle(img, (max(0, x0), 80), (min(IMG_W - 1, x1), 400), 130, -1)

    # 가까운 물체들 (큰 시차 -> 가까운 깊이)
    objects = [
        # (cx, cy, radius, depth_disp, brightness)
        (160, 200, 90,  32, 210),   # 가장 가까운 큰 원
        (420, 180, 70,  24, 190),   # 중간 거리 원
        (290, 320, 55,  18, 170),   # 중간 거리 원 2
        (100, 360, 40,  28, 230),   # 가까운 작은 원
        (540, 360, 45,  20, 150),   # 먼 작은 원
    ]
    for cx, cy, r, disp, bright in objects:
        # 시차에 비례하여 수평 이동
        shifted_cx = cx - int(shift_x * disp / 32)
        # 클램프
        shifted_cx = max(r, min(IMG_W - 1 - r, shifted_cx))
        # 구체 느낌: 방사형 그라데이션
        for dr in range(r, 0, -1):
            alpha = dr / r
            val = int(bright * alpha + 60 * (1 - alpha))
            cv2.circle(img, (shifted_cx, cy), dr, val, 1)
        cv2.circle(img, (shifted_cx, cy), 2, 255, -1)   # 하이라이트

    # 텍스처 노이즈 추가 (매칭 성능 향상)
    rng = np.random.default_rng(42 + abs(shift_x))
    noise = rng.integers(-12, 12, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def make_stereo_pair(baseline_px: int = 32):
    """좌.우 스테레오 이미지 쌍을 반환합니다."""
    left  = render_scene(shift_x=0)
    right = render_scene(shift_x=baseline_px)
    return left, right


# -- 시차 맵 계산 ----------------------------------------------------------------

def compute_disparity_bm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """StereoBM으로 시차 맵을 계산합니다 (빠른 처리)."""
    stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
    disp = stereo.compute(left, right).astype(np.float32) / 16.0
    return disp


def compute_disparity_sgbm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """StereoSGBM으로 시차 맵을 계산합니다 (고품질)."""
    num_disp = 64
    block    = 5
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8  * 3 * block ** 2,
        P2=32 * 3 * block ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = stereo.compute(left, right).astype(np.float32) / 16.0
    return disp


def disp_to_colormap(disp: np.ndarray) -> np.ndarray:
    """시차 맵을 TURBO 컬러맵으로 변환합니다."""
    d_min = disp[disp > 0].min() if (disp > 0).any() else 0
    d_max = disp.max() if disp.max() > 0 else 1
    norm = np.clip((disp - d_min) / (d_max - d_min + 1e-6), 0, 1)
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    # 유효하지 않은 영역(시차=0) 검은색 처리
    color[disp <= 0] = 0
    return color


def disparity_to_depth(disp: np.ndarray, focal: float, baseline: float) -> np.ndarray:
    """시차 맵을 깊이(미터)로 변환합니다."""
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(disp > 0, focal * baseline / disp, 0)
    return depth


# -- 저장 ----------------------------------------------------------------------

def save_result(left, right, disp_bm, disp_sgbm):
    """결과 이미지를 저장합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    color_bm   = disp_to_colormap(disp_bm)
    color_sgbm = disp_to_colormap(disp_sgbm)
    depth_sgbm = disparity_to_depth(disp_sgbm, FOCAL_LEN, BASELINE)

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Stereo Depth Estimation", fontsize=15, fontweight='bold')

    # 행 1
    axes[0, 0].imshow(left,  cmap='gray'); axes[0, 0].set_title("Left Image (좌안)")
    axes[0, 1].imshow(right, cmap='gray'); axes[0, 1].set_title("Right Image (우안)")
    axes[0, 2].imshow(cv2.cvtColor(color_bm, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("Disparity Map - StereoBM")

    # 행 2
    axes[1, 0].imshow(cv2.cvtColor(color_sgbm, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Disparity Map - StereoSGBM (고품질)")

    depth_vis = np.where(depth_sgbm > 0, depth_sgbm, np.nan)
    im = axes[1, 1].imshow(depth_vis, cmap='plasma_r', vmin=0.05, vmax=1.5)
    axes[1, 1].set_title("Depth Map (미터, SGBM 기반)")
    plt.colorbar(im, ax=axes[1, 1], label="Depth (m)")

    # 시차 히스토그램
    valid_bm   = disp_bm[disp_bm > 0].ravel()
    valid_sgbm = disp_sgbm[disp_sgbm > 0].ravel()
    axes[1, 2].hist(valid_bm,   bins=60, alpha=0.6, color='steelblue', label='StereoBM')
    axes[1, 2].hist(valid_sgbm, bins=60, alpha=0.6, color='tomato',    label='StereoSGBM')
    axes[1, 2].set_title("시차 분포 히스토그램")
    axes[1, 2].set_xlabel("Disparity (px)")
    axes[1, 2].set_ylabel("Pixel count")
    axes[1, 2].legend()

    for ax in axes.flat[:-1]:  # 히스토그램 제외
        if ax != axes[1, 2]:
            ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "stereo_depth_result.png")
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"  결과 저장: {out_path}")


def main():
    print("=" * 55)
    print("  스테레오 깊이 추정 예제")
    print("=" * 55)

    print("[1/4] 합성 스테레오 이미지 쌍 생성 중...")
    left, right = make_stereo_pair(baseline_px=32)

    print("[2/4] StereoBM 시차 맵 계산 중...")
    disp_bm = compute_disparity_bm(left, right)

    print("[3/4] StereoSGBM 시차 맵 계산 중...")
    disp_sgbm = compute_disparity_sgbm(left, right)

    depth = disparity_to_depth(disp_sgbm, FOCAL_LEN, BASELINE)
    valid = depth[depth > 0]
    if valid.size:
        print(f"\n  -- 깊이 통계 (SGBM) --")
        print(f"  유효 픽셀 : {valid.size:,}")
        print(f"  최소 깊이 : {valid.min():.3f} m")
        print(f"  최대 깊이 : {valid.max():.3f} m")
        print(f"  평균 깊이 : {valid.mean():.3f} m")

    print("\n[4/4] 결과 이미지 저장 중...")
    save_result(left, right, disp_bm, disp_sgbm)

    print("\n완료!")


if __name__ == "__main__":
    main()
