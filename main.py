"""문장 하나의 정보 추출·감성 분석 또는 개인정보 마스킹을 실행한다."""

import argparse
import json
import sys

from extractor import extract, mask_personal_info
from sentiment import analyze, analyze_aspects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="분석할 텍스트. 생략하면 표준 입력에서 읽습니다.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mask", action="store_true", help="마스킹한 문장만 출력")
    mode.add_argument("--aspects", action="store_true", help="속성별 감성 결과도 함께 출력")
    args = parser.parse_args()
    if args.text is None and sys.stdin.isatty():
        parser.error("--text로 문장을 지정하거나 표준 입력으로 전달하세요.")
    text = args.text if args.text is not None else sys.stdin.read()
    if not text.strip():
        parser.error("분석할 문장이 비어 있습니다.")
    if args.mask:
        print(mask_personal_info(text))
        return
    result = {"entities": extract(text), "sentiment": analyze(text)}
    if args.aspects:
        result["aspects"] = analyze_aspects(text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
