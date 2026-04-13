"""
카메라 캘리브레이션 예제
========================
체커보드 패턴을 프로그래밍 방식으로 합성 생성한 뒤,
Zhang's method 기반의 카메라 캘리브레이션을 수행합니다.

주요 단계:
  1. 다양한 시점(원근 변환)의 합성 체커보드 이미지 생성
  2. 서브픽셀 정밀도의 코너 검출
  3. cv2.calibrateCamera()로 내부 파라미터(K) 및 왜곡 계수(dist) 산출
  4. 보정 전/후 이미지 비교 저장

결과 파일: output/calibration_result.png
"""

import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib.pyplot as plt


# ---- 설정 -----------------------------------------------------------------------
BOARD_W = 9          # 내부 코너 열 수
BOARD_H = 6          # 내부 코너 행 수
SQUARE_PX = 60       # 한 칸 픽셀 크기
N_IMAGES = 25        # 생성할 가상 캘리브레이션 이미지 수
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


def make_checkerboard(rows: int, cols: int, sq: int) -> np.ndarray:
    """체커보드 이미지(그레이스케일)를 생성합니다."""
    h = (rows + 1) * sq
    w = (cols + 1) * sq
    img = np.zeros((h, w), dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = r * sq, c * sq
                img[y0:y0 + sq, x0:x0 + sq] = 255
    return img


def apply_random_transform(img: np.ndarray, rng: np.random.Generator,
                           out_w: int = 700, out_h: int = 500) -> np.ndarray:
    """
    랜덤 회전/스케일/약한 원근 변환으로 다양한 시점의 이미지를 생성합니다.
    체커보드 코너가 출력 이미지 경계 안에 충분히 들어오도록 패딩을 유지합니다.
    """
    h, w = img.shape[:2]

    # 회전 + 스케일 (작게 유지하여 코너가 잘리지 않도록)
    angle = float(rng.uniform(-18, 18))
    scale = float(rng.uniform(0.55, 0.80))

    # 회전 행렬 (출력 이미지 중앙 기준)
    cx, cy = out_w / 2, out_h / 2
    M_rot = cv2.getRotationMatrix2D((cx, cy), angle, scale)

    # 체커보드를 출력 이미지 중앙으로 평행 이동
    tx = cx - w * scale / 2
    ty = cy - h * scale / 2
    M_rot[0, 2] += tx
    M_rot[1, 2] += ty

    transformed = cv2.warpAffine(
        img, M_rot, (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderValue=128,   # 회색 패딩 (흰색/검정 아님)
    )

    # 약한 원근 왜곡 추가 (시점 다양화)
    jitter_mag = int(min(out_w, out_h) * 0.04)
    pts_src = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    pts_dst = pts_src + rng.uniform(-jitter_mag, jitter_mag, (4, 2)).astype(np.float32)
    pts_dst = np.clip(pts_dst, 0, [out_w - 1, out_h - 1]).astype(np.float32)
    M_persp = cv2.getPerspectiveTransform(pts_src, pts_dst)
    result = cv2.warpPerspective(transformed, M_persp, (out_w, out_h),
                                 borderValue=128)
    return result


def generate_synthetic_images(n: int, rng: np.random.Generator):
    """합성 캘리브레이션 이미지 리스트를 반환합니다."""
    base = make_checkerboard(BOARD_H, BOARD_W, SQUARE_PX)
    images = []
    for _ in range(n):
        warped = apply_random_transform(base, rng)
        # 가우시안 노이즈 추가
        noise = rng.integers(0, 6, warped.shape, dtype=np.uint8)
        noisy = cv2.add(warped, noise)
        images.append(noisy)
    return images


def calibrate(images):
    """
    체커보드 코너를 검출하고 카메라 캘리브레이션을 수행합니다.

    Returns
    -------
    ret      : 재투영 오차 RMS
    K        : 카메라 내부 행렬 (3x3)
    dist     : 왜곡 계수 (1x5)
    rvecs    : 각 이미지의 회전 벡터
    tvecs    : 각 이미지의 이동 벡터
    good_imgs: 코너 검출에 성공한 이미지 리스트
    """
    objp = np.zeros((BOARD_H * BOARD_W, 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD_W, 0:BOARD_H].T.reshape(-1, 2)

    obj_points, img_points, good_imgs = [], [], []

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for img in images:
        found, corners = cv2.findChessboardCorners(img, (BOARD_W, BOARD_H), None)
        if not found:
            continue
        corners_sub = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners_sub)
        good_imgs.append(img)

    if len(obj_points) < 5:
        print("[경고] 코너 검출 성공 이미지가 5장 미만입니다. 이미지 수를 늘려보세요.")
        sys.exit(1)

    print(f"  코너 검출 성공: {len(obj_points)} / {len(images)} 장")

    h, w = images[0].shape[:2]
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None
    )
    return ret, K, dist, rvecs, tvecs, good_imgs


def draw_corners_on_image(img: np.ndarray) -> np.ndarray:
    """코너를 컬러 이미지 위에 표시합니다."""
    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    found, corners = cv2.findChessboardCorners(img, (BOARD_W, BOARD_H), None)
    if found:
        cv2.drawChessboardCorners(color, (BOARD_W, BOARD_H), corners, found)
    return color


def save_result(ret, K, dist, good_imgs):
    """결과 비교 이미지를 저장합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 보정 전/후 비교용 이미지 선택 (첫 번째)
    src = good_imgs[0]
    h, w = src.shape[:2]
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
    undistorted = cv2.undistort(src, K, dist, None, new_K)

    corner_img = draw_corners_on_image(src)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Camera Calibration  |  RMS 재투영 오차: {ret:.4f} px",
        fontsize=14, fontweight='bold'
    )

    axes[0].imshow(src, cmap='gray')
    axes[0].set_title("원본 합성 체커보드")
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(corner_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"코너 검출 결과\n({BOARD_W}x{BOARD_H} 내부 코너)")
    axes[1].axis('off')

    axes[2].imshow(undistorted, cmap='gray')
    axes[2].set_title("왜곡 보정(Undistortion) 결과")
    axes[2].axis('off')

    # 카메라 행렬 텍스트
    info = (
        f"fx={K[0,0]:.1f}  fy={K[1,1]:.1f}\n"
        f"cx={K[0,2]:.1f}  cy={K[1,2]:.1f}\n"
        f"k1={dist[0,0]:.4f}  k2={dist[0,1]:.4f}"
    )
    fig.text(0.5, 0.01, info, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    out_path = os.path.join(OUTPUT_DIR, "calibration_result.png")
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  결과 저장: {out_path}")


def main():
    print("=" * 55)
    print("  카메라 캘리브레이션 예제")
    print("=" * 55)

    rng = np.random.default_rng(42)

    print(f"[1/3] 합성 체커보드 이미지 {N_IMAGES}장 생성 중...")
    images = generate_synthetic_images(N_IMAGES, rng)

    print("[2/3] 카메라 캘리브레이션 수행 중...")
    ret, K, dist, rvecs, tvecs, good_imgs = calibrate(images)

    print(f"\n  -- 캘리브레이션 결과 --")
    print(f"  RMS 재투영 오차 : {ret:.4f} px")
    print(f"  초점 거리       : fx={K[0,0]:.2f}, fy={K[1,1]:.2f}")
    print(f"  주점(Principal) : cx={K[0,2]:.2f}, cy={K[1,2]:.2f}")
    print(f"  왜곡 계수       : {dist.ravel()[:2]}")

    print("[3/3] 결과 이미지 저장 중...")
    save_result(ret, K, dist, good_imgs)

    print("\n완료!")


if __name__ == "__main__":
    main()
