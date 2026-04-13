"""
이미지 처리 파이프라인 예제
============================
프로그래밍 방식으로 테스트 이미지를 생성하고,
실무에서 자주 사용하는 필터, 에지 검출, 모폴로지 연산을
단계적으로 적용하여 비교 결과를 시각화합니다.

주요 단계:
  1. 도형(원, 사각형, 삼각형, 텍스트)이 포함된 테스트 이미지 생성
  2. 평활화 필터: Gaussian, Median, Bilateral
  3. 에지 검출: Canny, Sobel(X+Y), Laplacian
  4. 모폴로지 연산: Erosion, Dilation, Opening, Closing

결과 파일: output/image_processing_result.png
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
IMG_SIZE = (480, 640)   # (height, width)


# ---- 테스트 이미지 생성 ----------------------------------------------------------

def make_test_image(size=IMG_SIZE) -> np.ndarray:
    """
    다양한 도형과 텍스트가 포함된 그레이스케일 테스트 이미지를 생성합니다.
    에지 검출, 필터 성능 평가에 적합한 구조를 갖습니다.
    """
    h, w = size
    img = np.full((h, w), 40, dtype=np.uint8)

    # 밝은 배경 직사각형 영역
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), 200, -1)

    # 내부 도형들
    cv2.circle(img, (160, 140), 90, 80, -1)           # 어두운 원
    cv2.circle(img, (160, 140), 50, 220, -1)           # 밝은 내부 원
    cv2.circle(img, (160, 140), 15, 40, -1)            # 중심점

    cv2.rectangle(img, (320, 60), (560, 240), 60, -1)  # 어두운 사각형
    cv2.rectangle(img, (350, 90), (530, 210), 230, -1) # 밝은 내부 사각형

    # 삼각형
    tri = np.array([[160, 340], [60, 440], [260, 440]], np.int32)
    cv2.fillPoly(img, [tri], 100)
    tri_inner = np.array([[160, 370], [90, 430], [230, 430]], np.int32)
    cv2.fillPoly(img, [tri_inner], 200)

    # 타원
    cv2.ellipse(img, (450, 370), (120, 70), 30, 0, 360, 70, -1)
    cv2.ellipse(img, (450, 370), (80, 45), 30, 0, 360, 210, -1)

    # 그라데이션 바
    for i in range(w - 40):
        val = int(i / (w - 40) * 215)
        img[h - 60:h - 30, 20 + i] = val

    # 인위적 노이즈 추가 (Salt & Pepper)
    rng = np.random.default_rng(7)
    noise_mask = rng.random((h, w))
    img[noise_mask < 0.01] = 0
    img[noise_mask > 0.99] = 255

    return img


# ---- 필터 함수들 -----------------------------------------------------------------

def apply_filters(img: np.ndarray) -> dict:
    """가우시안, 미디언, 바이래터럴 필터를 적용합니다."""
    return {
        "Gaussian (5x5)":   cv2.GaussianBlur(img, (5, 5), 1.5),
        "Median (5x5)":     cv2.medianBlur(img, 5),
        "Bilateral\n(d=9)": cv2.bilateralFilter(img, 9, 75, 75),
    }


def apply_edge_detection(img: np.ndarray) -> dict:
    """Canny, Sobel, Laplacian 에지 검출을 수행합니다."""
    blurred = cv2.GaussianBlur(img, (5, 5), 1.2)

    # Sobel X + Y 합성
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    sobel_norm = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Laplacian
    lap = cv2.Laplacian(blurred, cv2.CV_64F)
    lap_norm = cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return {
        "Canny\n(50, 150)":  cv2.Canny(blurred, 50, 150),
        "Sobel\n(X^2+Y^2)^0.5": sobel_norm,
        "Laplacian\n|nabla^2 f|":  lap_norm,
    }


def apply_morphology(img: np.ndarray) -> dict:
    """침식, 팽창, 열기(Opening), 닫기(Closing) 연산을 수행합니다."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return {
        "Binary\n원본":         binary,
        "Erosion\n(침식)":      cv2.erode(binary, kernel, iterations=1),
        "Dilation\n(팽창)":     cv2.dilate(binary, kernel, iterations=1),
        "Opening\n(열기)":      cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel),
        "Closing\n(닫기)":      cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel),
    }


# ---- 저장 -----------------------------------------------------------------------

def save_result(img, filters, edges, morphs):
    """모든 결과를 하나의 비교 이미지로 저장합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("Image Processing Pipeline", fontsize=16, fontweight='bold', y=0.98)

    # 행 1: 원본 + 필터 (1+3=4 서브플롯)
    row1_titles = ["원본 테스트 이미지"] + list(filters.keys())
    row1_imgs   = [img] + list(filters.values())

    for i, (title, im) in enumerate(zip(row1_titles, row1_imgs)):
        ax = fig.add_subplot(3, 5, i + 1)
        ax.imshow(im, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    # 행 1 레이블
    fig.add_subplot(3, 5, 5).axis('off')   # 빈 칸

    # 행 2: 에지 검출 (3 서브플롯)
    for i, (title, im) in enumerate(edges.items()):
        ax = fig.add_subplot(3, 5, 6 + i)
        ax.imshow(im, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    fig.add_subplot(3, 5, 9).axis('off')
    fig.add_subplot(3, 5, 10).axis('off')

    # 행 3: 모폴로지 (5 서브플롯)
    for i, (title, im) in enumerate(morphs.items()):
        ax = fig.add_subplot(3, 5, 11 + i)
        ax.imshow(im, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    # 섹션 레이블
    for row, label in [(0.96, "필터링"), (0.65, "에지 검출"), (0.35, "모폴로지 연산")]:
        fig.text(0.01, row, label, fontsize=11, fontweight='bold',
                 color='steelblue', va='top')

    plt.tight_layout(rect=[0.03, 0, 1, 0.97])
    out_path = os.path.join(OUTPUT_DIR, "image_processing_result.png")
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"  결과 저장: {out_path}")


def main():
    print("=" * 55)
    print("  이미지 처리 파이프라인 예제")
    print("=" * 55)

    print("[1/4] 테스트 이미지 생성 중...")
    img = make_test_image()

    print("[2/4] 평활화 필터 적용 중... (Gaussian / Median / Bilateral)")
    filters = apply_filters(img)

    print("[3/4] 에지 검출 수행 중... (Canny / Sobel / Laplacian)")
    edges = apply_edge_detection(img)

    print("[4/4] 모폴로지 연산 수행 중... (Erosion / Dilation / Opening / Closing)")
    morphs = apply_morphology(img)

    print("  결과 이미지 저장 중...")
    save_result(img, filters, edges, morphs)

    print("\n완료!")


if __name__ == "__main__":
    main()
