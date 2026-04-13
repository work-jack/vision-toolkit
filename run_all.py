# -*- coding: utf-8 -*-
"""
Vision Toolkit - 전체 예제 일괄 실행 스크립트
==============================================
examples/ 디렉토리의 모든 예제를 순서대로 실행하고
각 예제의 소요 시간과 성공 여부를 요약 출력합니다.

사용법:
    python run_all.py
"""

import subprocess
import sys
import time
import os


EXAMPLES = [
    ("카메라 캘리브레이션",  "examples/camera_calibration.py"),
    ("이미지 처리 파이프라인", "examples/image_processing.py"),
    ("객체 계측",            "examples/object_measurement.py"),
    ("스테레오 깊이 추정",   "examples/stereo_depth.py"),
    ("특징점 매칭",          "examples/feature_matching.py"),
]

# 프로젝트 루트 (이 파일의 위치)
ROOT = os.path.dirname(os.path.abspath(__file__))


def run_example(name: str, script: str) -> tuple:
    """
    단일 예제를 실행하고 (성공여부, 소요시간, 오류메시지) 를 반환합니다.
    """
    script_path = os.path.join(ROOT, script)
    start = time.time()
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, timeout=120,
            cwd=ROOT,
        )
        elapsed = time.time() - start
        if result.returncode == 0:
            return True, elapsed, ""
        else:
            return False, elapsed, result.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, time.time() - start, "타임아웃 (120초 초과)"
    except Exception as e:
        return False, time.time() - start, str(e)


def main():
    print("=" * 60)
    print("  Vision Toolkit - 전체 예제 실행")
    print("=" * 60)
    print(f"  Python: {sys.version.split()[0]}")
    print(f"  예제 수: {len(EXAMPLES)}개")
    print()

    results = []
    total_start = time.time()

    for i, (name, script) in enumerate(EXAMPLES, 1):
        print(f"[{i}/{len(EXAMPLES)}] {name} 실행 중...")
        print("-" * 50)
        ok, elapsed, err = run_example(name, script)

        status = "완료" if ok else "실패"
        print(f"  -> {status} ({elapsed:.1f}초)")
        if not ok and err:
            print(f"  오류: {err[:200]}")
        print()
        results.append((name, ok, elapsed, err))

    total_elapsed = time.time() - total_start

    # 요약 출력
    print("=" * 60)
    print("  실행 요약")
    print("=" * 60)
    passed = sum(1 for _, ok, _, _ in results if ok)
    failed = len(results) - passed

    for name, ok, elapsed, _ in results:
        icon = "OK" if ok else "NG"
        print(f"  [{icon}]  {name:<22}  {elapsed:>5.1f}초")

    print("-" * 60)
    print(f"  결과: {passed}개 성공 / {failed}개 실패  (총 {total_elapsed:.1f}초)")
    print()

    if failed == 0:
        print("  모든 예제가 성공적으로 완료되었습니다.")
        out_dir = os.path.join(ROOT, 'output')
        print(f"  결과 이미지 위치: {out_dir}")
    else:
        print("  일부 예제 실행에 실패했습니다. 오류 메시지를 확인해주세요.")
        print("  의존성 설치 확인: pip install -r requirements.txt")

    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
