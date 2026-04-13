"""
객체 계측 예제
==============
윤곽선(Contour) 분석을 통해 이미지 내 기하학적 객체의
면적, 둘레, 바운딩 박스, 원형도(Circularity) 등을 측정하고
결과를 이미지에 주석으로 표시합니다.

주요 단계:
  1. 다양한 크기의 원.사각형.삼각형이 포함된 샘플 이미지 생성
  2. cv2.findContours()로 윤곽선 검출
  3. 각 윤곽선의 면적, 둘레, 바운딩 박스 계산
  4. 원형도(Circularity = 4pi.Area / Perimeter^2)로 형태 분류
  5. 측정값을 이미지 위에 텍스트로 표시

결과 파일: output/object_measurement_result.png
"""

import os
import math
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
IMG_H, IMG_W = 600, 800


# -- 샘플 이미지 생성 -----------------------------------------------------------

def make_sample_image() -> np.ndarray:
    """
    계측 테스트용 도형 이미지(BGR)를 생성합니다.
    각 도형은 서로 겹치지 않도록 배치됩니다.
    """
    img = np.full((IMG_H, IMG_W, 3), 245, dtype=np.uint8)  # 밝은 회색 배경

    shapes = []

    # 원 (Circle)
    circles = [
        ((130, 120), 80, (180,  60,  60)),   # 큰 원 (파랑)
        ((320, 130), 55, (60,  180,  60)),   # 중간 원 (초록)
        ((490, 100), 35, (60,   60, 180)),   # 작은 원 (빨강)
    ]
    for center, r, color in circles:
        cv2.circle(img, center, r, color, -1)
        cv2.circle(img, center, r, (30, 30, 30), 2)
        shapes.append(("Circle", center, r, color))

    # 직사각형 (Rectangle)
    rects = [
        ((50,  300, 200, 160), (200, 100,  50)),   # 넓은 직사각형
        ((300, 290, 120, 130), ( 50, 200, 200)),   # 정사각형에 가까운 직사각형
        ((480, 310,  90,  70), (160,  50, 200)),   # 작은 직사각형
    ]
    for (x, y, w, h), color in rects:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 30), 2)
        shapes.append(("Rect", (x + w // 2, y + h // 2), (w, h), color))

    # 삼각형 (Triangle)
    triangles = [
        ([(130, 500), (50, 570), (210, 570)], (100, 180, 100)),
        ([(340, 490), (270, 570), (410, 570)], (180, 100, 150)),
        ([(530, 490), (480, 570), (580, 570)], (100, 140, 200)),
    ]
    for pts, color in triangles:
        arr = np.array(pts, np.int32)
        cv2.fillPoly(img, [arr], color)
        cv2.polylines(img, [arr], True, (30, 30, 30), 2)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        shapes.append(("Triangle", (cx, cy), None, color))

    return img


# -- 계측 분석 ------------------------------------------------------------------

def circularity(area: float, perimeter: float) -> float:
    """원형도(Circularity) 계산: 1.0에 가까울수록 원입니다."""
    if perimeter < 1e-6:
        return 0.0
    return (4 * math.pi * area) / (perimeter ** 2)


def classify_shape(circ: float, aspect: float) -> str:
    """원형도와 종횡비로 형태를 간단히 분류합니다."""
    if circ > 0.82:
        return "Circle"
    if 0.6 < circ <= 0.82:
        return "Triangle"
    if aspect < 1.3:
        return "Square"
    return "Rectangle"


def measure_contours(img_bgr: np.ndarray):
    """
    이미지에서 윤곽선을 검출하고 각 객체의 치수를 측정합니다.

    Returns
    -------
    annotated : 측정 결과가 표시된 BGR 이미지
    stats     : 각 객체의 측정값 딕셔너리 리스트
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    # 배경 잡음 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = img_bgr.copy()
    stats = []
    min_area = 500   # 너무 작은 윤곽선 무시

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        perim = cv2.arcLength(cnt, True)
        circ  = circularity(area, perim)

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / bh if bh > 0 else 1.0

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        shape_name = classify_shape(circ, aspect)

        # 바운딩 박스
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 200, 255), 1)
        # 윤곽선
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 100), 2)
        # 무게 중심
        cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

        # 주석 텍스트
        label_lines = [
            shape_name,
            f"A={area:.0f}px",
            f"P={perim:.0f}px",
            f"C={circ:.2f}",
        ]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        line_h = 14
        text_x = x + bw + 5
        text_y = y + 14
        for line in label_lines:
            # 텍스트 배경
            (tw, th), _ = cv2.getTextSize(line, font, font_scale, 1)
            cv2.rectangle(annotated,
                          (text_x - 2, text_y - th - 2),
                          (text_x + tw + 2, text_y + 2),
                          (255, 255, 255), -1)
            cv2.putText(annotated, line, (text_x, text_y),
                        font, font_scale, (20, 20, 20), 1, cv2.LINE_AA)
            text_y += line_h + 2

        stats.append({
            "shape":       shape_name,
            "area_px":     area,
            "perimeter_px": perim,
            "bbox":        (x, y, bw, bh),
            "circularity": circ,
            "centroid":    (cx, cy),
        })

    return annotated, stats


def save_result(original, annotated, stats):
    """결과 이미지를 저장하고 계측 표를 함께 출력합니다."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Object Measurement - Contour Analysis", fontsize=14, fontweight='bold')

    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("원본 이미지", fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"계측 결과 (검출 객체: {len(stats)}개)", fontsize=12)
    axes[1].axis('off')

    # 하단 계측 표
    if stats:
        col_labels = ["#", "형태", "면적(px^2)", "둘레(px)", "원형도", "BB WxH"]
        rows = []
        for i, s in enumerate(stats, 1):
            bw, bh = s["bbox"][2], s["bbox"][3]
            rows.append([
                str(i), s["shape"],
                f"{s['area_px']:.0f}",
                f"{s['perimeter_px']:.1f}",
                f"{s['circularity']:.3f}",
                f"{bw}x{bh}",
            ])
        tbl = plt.table(
            cellText=rows, colLabels=col_labels,
            loc='bottom', bbox=[0.0, -0.38, 1.0, 0.32],
            cellLoc='center',
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)

    plt.tight_layout(rect=[0, 0.15, 1, 1])
    out_path = os.path.join(OUTPUT_DIR, "object_measurement_result.png")
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"  결과 저장: {out_path}")


def main():
    print("=" * 55)
    print("  객체 계측 예제")
    print("=" * 55)

    print("[1/3] 샘플 이미지 생성 중...")
    img = make_sample_image()

    print("[2/3] 윤곽선 검출 및 계측 수행 중...")
    annotated, stats = measure_contours(img)

    print(f"\n  -- 계측 결과 ({len(stats)}개 객체) --")
    for i, s in enumerate(stats, 1):
        bw, bh = s["bbox"][2], s["bbox"][3]
        print(f"  [{i}] {s['shape']:<12}  "
              f"면적={s['area_px']:>7.0f}px^2  "
              f"둘레={s['perimeter_px']:>6.1f}px  "
              f"원형도={s['circularity']:.3f}  "
              f"BB={bw}x{bh}")

    print("\n[3/3] 결과 이미지 저장 중...")
    save_result(img, annotated, stats)

    print("\n완료!")


if __name__ == "__main__":
    main()
