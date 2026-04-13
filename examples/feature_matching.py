"""
특징점 매칭 예제
================
기준 이미지와 그로부터 회전.스케일.원근 변환된 이미지 사이에서
ORB 특징점을 검출하고 BFMatcher로 매칭한 뒤,
RANSAC 기반 호모그래피(Homography)를 추정합니다.

주요 단계:
  1. 텍스처가 풍부한 기준 이미지 생성
  2. 회전.스케일.원근 변환 적용하여 타깃 이미지 생성
  3. ORB 특징점 검출 및 기술자(Descriptor) 추출
  4. BFMatcher + Lowe's ratio test로 우수한 매칭 선별
  5. cv2.findHomography (RANSAC)로 호모그래피 추정
  6. 기준 이미지 테두리를 타깃 이미지에 투영(프로젝션)

결과 파일: output/feature_matching_result.png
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


# -- 기준 이미지 생성 -----------------------------------------------------------

def make_reference_image(h: int = IMG_H, w: int = IMG_W) -> np.ndarray:
    """
    특징점 검출에 적합한 텍스처 풍부한 기준 이미지(BGR)를 생성합니다.
    다양한 도형, 격자 패턴, 텍스트로 구성됩니다.
    """
    img = np.full((h, w, 3), (240, 235, 228), dtype=np.uint8)

    # 격자 패턴 (배경)
    for x in range(0, w, 32):
        cv2.line(img, (x, 0), (x, h), (210, 210, 210), 1)
    for y in range(0, h, 32):
        cv2.line(img, (0, y), (w, y), (210, 210, 210), 1)

    # 다채로운 도형
    shapes = [
        ("circle",  (120, 120),  80,  0, (70,  130, 200)),
        ("circle",  (360, 240),  60,  0, (180,  70, 100)),
        ("circle",  (550, 150),  50,  0, ( 70, 180, 100)),
        ("circle",  (200, 350),  45,  0, (200, 150,  50)),
        ("rect",    (300,  60), 200, 80, (100, 100, 200)),
        ("rect",    ( 40, 280), 120, 80, (200, 100, 100)),
        ("rect",    (430, 340), 160, 90, (100, 180, 180)),
    ]
    for s in shapes:
        kind = s[0]
        if kind == "circle":
            _, center, r, _, color = s
            cv2.circle(img, center, r, color, -1)
            cv2.circle(img, center, r, (30, 30, 30), 2)
            # 내부 링
            cv2.circle(img, center, r // 2, (255, 255, 255), 2)
        elif kind == "rect":
            _, (x, y), rw, rh, color = s
            cv2.rectangle(img, (x, y), (x + rw, y + rh), color, -1)
            cv2.rectangle(img, (x, y), (x + rw, y + rh), (30, 30, 30), 2)

    # 대각선 패턴
    for i in range(0, w + h, 48):
        cv2.line(img, (i, 0), (0, i), (180, 180, 180), 1)

    # 텍스트 레이블
    cv2.putText(img, "REFERENCE", (w // 2 - 120, h - 20),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (50, 50, 50), 2, cv2.LINE_AA)

    return img


def apply_transform(img: np.ndarray, rng: np.random.Generator) -> tuple:
    """
    이미지에 회전.스케일.원근 변환을 적용합니다.

    Returns
    -------
    transformed : 변환된 이미지
    M_affine    : 아핀 변환 행렬 (참고용)
    """
    h, w = img.shape[:2]

    # 1. 회전 + 스케일
    angle = float(rng.integers(-30, 30))
    scale = float(rng.uniform(0.75, 1.15))
    cx, cy = w / 2, h / 2
    M_rot = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    rotated = cv2.warpAffine(img, M_rot, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

    # 2. 약한 원근 변환
    margin = int(min(h, w) * 0.08)
    pts_src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter  = rng.integers(-margin, margin, (4, 2)).astype(np.float32)
    pts_dst = pts_src + jitter
    pts_dst = np.clip(pts_dst, 0, [w - 1, h - 1]).astype(np.float32)
    M_persp = cv2.getPerspectiveTransform(pts_src, pts_dst)
    transformed = cv2.warpPerspective(rotated, M_persp, (w, h),
                                      borderMode=cv2.BORDER_REPLICATE)

    return transformed, M_rot


# -- 특징점 매칭 ----------------------------------------------------------------

def detect_and_match(img1_bgr: np.ndarray, img2_bgr: np.ndarray):
    """
    ORB로 특징점을 검출하고 BFMatcher + ratio test로 매칭합니다.

    Returns
    -------
    kp1, kp2    : 각 이미지의 키포인트 리스트
    good_matches: ratio test 통과 매칭 리스트
    """
    orb = cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8)

    gray1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return kp1, kp2, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    return kp1, kp2, good


def find_homography(kp1, kp2, good_matches):
    """RANSAC 기반 호모그래피를 추정합니다."""
    if len(good_matches) < 4:
        return None, None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    return H, mask


def draw_projected_border(img1: np.ndarray, img2: np.ndarray, H: np.ndarray) -> np.ndarray:
    """기준 이미지 테두리를 호모그래피로 타깃 이미지에 투영합니다."""
    result = img2.copy()
    if H is None:
        return result
    h, w = img1.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H)
    result = cv2.polylines(result, [np.int32(projected)],
                           True, (0, 255, 0), 3, cv2.LINE_AA)
    return result


# -- 저장 ----------------------------------------------------------------------

def save_result(ref, target, kp1, kp2, good_matches, H, mask):
    """결과 이미지를 저장합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 매칭 시각화 (상위 50개 inlier 우선)
    inlier_matches = []
    if mask is not None:
        for i, m in enumerate(good_matches):
            if mask[i]:
                inlier_matches.append(m)
    draw_matches = (inlier_matches if inlier_matches else good_matches)[:50]

    match_img = cv2.drawMatches(
        ref, kp1, target, kp2, draw_matches, None,
        matchColor=(0, 230, 100),
        singlePointColor=(200, 200, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    # 테두리 투영
    projected = draw_projected_border(ref, target, H)

    # 특징점만 표시
    kp_img1 = cv2.drawKeypoints(ref, kp1, None,
                                 color=(0, 200, 255),
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    kp_img2 = cv2.drawKeypoints(target, kp2, None,
                                 color=(0, 200, 255),
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    inliers = int(mask.sum()) if mask is not None else 0

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle(
        f"Feature Matching (ORB + BFMatcher)  |  "
        f"매칭: {len(good_matches)}개  인라이어: {inliers}개",
        fontsize=13, fontweight='bold'
    )

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(cv2.cvtColor(kp_img1, cv2.COLOR_BGR2RGB))
    ax1.set_title(f"Reference - 특징점 {len(kp1)}개 검출")
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(cv2.cvtColor(kp_img2, cv2.COLOR_BGR2RGB))
    ax2.set_title(f"Target (변환) - 특징점 {len(kp2)}개 검출")
    ax2.axis('off')

    ax3 = fig.add_subplot(2, 1, 2)
    ax3.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
    ax3.set_title("매칭 결과 (초록: 인라이어 매칭선, 노랑: 키포인트)")
    ax3.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "feature_matching_result.png")
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  결과 저장: {out_path}")

    # 투영 결과 별도 저장
    proj_path = os.path.join(OUTPUT_DIR, "feature_matching_projection.png")
    cv2.imwrite(proj_path, projected)
    print(f"  투영 결과: {proj_path}")


def main():
    print("=" * 55)
    print("  특징점 매칭 예제 (ORB + BFMatcher + RANSAC)")
    print("=" * 55)

    rng = np.random.default_rng(99)

    print("[1/4] 기준 이미지 생성 중...")
    ref = make_reference_image()

    print("[2/4] 타깃 이미지 변환 적용 중... (회전.스케일.원근)")
    target, _ = apply_transform(ref, rng)

    print("[3/4] ORB 특징점 검출 및 매칭 수행 중...")
    kp1, kp2, good_matches = detect_and_match(ref, target)
    H, mask = find_homography(kp1, kp2, good_matches)

    inliers = int(mask.sum()) if mask is not None else 0
    print(f"\n  -- 매칭 결과 --")
    print(f"  기준 이미지 특징점  : {len(kp1)}개")
    print(f"  타깃 이미지 특징점  : {len(kp2)}개")
    print(f"  ratio test 통과    : {len(good_matches)}개")
    print(f"  RANSAC 인라이어    : {inliers}개")
    if H is not None:
        print(f"  호모그래피 추정    : 성공")
    else:
        print(f"  호모그래피 추정    : 실패 (매칭 부족)")

    print("\n[4/4] 결과 이미지 저장 중...")
    save_result(ref, target, kp1, kp2, good_matches, H, mask)

    print("\n완료!")


if __name__ == "__main__":
    main()
