"""문장 하나의 정보 추출·감성 분석 또는 개인정보 마스킹을 실행한다."""

import argparse
import json
import sys

from extractor import extract, mask_personal_info
from sentiment import analyze, analyze_aspects


def main():
    # 실행 흐름은 입력 문장 읽기 → 분석 함수 호출 → 결과 출력이다.
    # --mask는 문장을 가려서 돌려주고, --aspects는 기본 분석에 음식·가격 같은 항목별 점수를 덧붙인다.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="분석할 텍스트. 생략하면 표준 입력에서 읽습니다.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mask", action="store_true", help="마스킹한 문장만 출력")
    mode.add_argument("--aspects", action="store_true", help="속성별 감성 결과도 함께 출력")
    args = parser.parse_args()
    # --text가 없으면 파이프로 전달된 문장을 읽는다. 터미널에서 그냥 실행했다면 사용법을 안내한다.
    if args.text is None and sys.stdin.isatty():
        parser.error("--text로 문장을 지정하거나 표준 입력으로 전달하세요.")
    text = args.text if args.text is not None else sys.stdin.read()
    if not text.strip():
        parser.error("분석할 문장이 비어 있습니다.")
    if args.mask:
        print(mask_personal_info(text))
        return
    # 두 함수는 같은 원문을 읽는다. extract()는 날짜·금액 등의 위치와 값을, analyze()는 감성 판단의 근거를 돌려준다.
    result = {"entities": extract(text), "sentiment": analyze(text)}
    if args.aspects:
        result["aspects"] = analyze_aspects(text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    # 'python main.py'로 실행했을 때 여기서 시작한다.
    main()
