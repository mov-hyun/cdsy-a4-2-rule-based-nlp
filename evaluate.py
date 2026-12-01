"""고정 정답 데이터로 정보 추출, 감성 규칙과 TF-IDF 분류를 평가한다."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tfidf import CentroidClassifier

ROOT = Path(__file__).resolve().parent
KINDS = ("email", "phone", "date", "money", "url")
LABELS = ("negative", "positive")
SETTINGS = {
    "dictionary": (False, False),
    "negation": (True, False),
    "intensity": (False, True),
    "full": (True, True),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def ratio(num, den):
    return num / den if den else 0.0


def classification_metrics(gold, predicted):
    if len(gold) != len(predicted) or not gold:
        raise ValueError("동일한 길이의 비어 있지 않은 정답과 예측이 필요합니다.")
    # 행은 실제 별점 레이블, 열은 예측이다. 유보도 실제 레이블의 행에 남아 오답으로 집계된다.
    matrix = {label: dict.fromkeys((*LABELS, "neutral"), 0) for label in LABELS}
    for expected, actual in zip(gold, predicted):
        matrix[expected][actual] += 1
    classes = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted_count = sum(row[label] for row in matrix.values())
        # 한 클래스의 F1은 2 × 정답 수 / (그 클래스로 예측한 수 + 그 클래스의 실제 수)이다.
        # 긍정과 부정의 F1을 같은 비중으로 평균하면 아래 macro_f1이 된다.
        classes[label] = {
            "precision": ratio(tp, predicted_count), "recall": ratio(tp, support),
            "f1": ratio(2 * tp, predicted_count + support), "support": support,
        }
    return {
        "n": len(gold), "accuracy": sum(matrix[label][label] for label in LABELS) / len(gold),
        "macro_f1": sum(c["f1"] for c in classes.values()) / len(classes),
        "classes": classes, "confusion": matrix,
    }


def match_entities(expected, predicted):
    # 1:1 대조. 같은 값의 전화번호가 두 번 나오면 위치별로 각각 채점한다.
    remaining = list(expected)
    tp, fp = [], []
    for item in predicted:
        if item in remaining:
            remaining.remove(item)
            tp.append(item)
        else:
            fp.append(item)
    return tp, fp, remaining


def extraction_evaluation(rows):
    from extractor import extract

    totals = {kind: Counter(tp=0, fp=0, fn=0, positive_sentences=0) for kind in KINDS}
    errors = []
    for row in rows:
        text, gold = row["text"], row["entities"]
        for entity in gold:
            if entity["kind"] not in KINDS or entity["raw"] != text[entity["start"]:entity["end"]]:
                raise ValueError(f"정답 위치 또는 유형 오류: {row['id']}")
        for kind in {entity["kind"] for entity in gold}:
            totals[kind]["positive_sentences"] += 1
        tp, fp, fn = match_entities(gold, extract(text))
        for key, group in (("tp", tp), ("fp", fp), ("fn", fn)):
            for entity in group:
                totals[entity["kind"]][key] += 1
        if fp or fn:
            errors.append({"id": row["id"], "text": text, "fp": fp, "fn": fn, "note": row["note"]})
    for counts in totals.values():
        counts["precision"] = ratio(counts["tp"], counts["tp"] + counts["fp"])
        counts["recall"] = ratio(counts["tp"], counts["tp"] + counts["fn"])
    return {"sentences": len(rows), "error_sentences": len(errors), "per_kind": totals}, errors


def sentiment_evaluation(rows):
    from sentiment import analyze

    gold = [row["label"] for row in rows]
    outputs = {}
    metrics = {}
    binary = {}
    # 동일한 리뷰에 부정·강조 규칙만 바꿔 적용한다. 각 설정에서 유보와 이진 판정을 따로 채점한다.
    for name, (negation, intensity) in SETTINGS.items():
        outputs[name] = [analyze(row["text"], use_negation=negation, use_intensity=intensity)
                         for row in rows]
        metrics[name] = classification_metrics(gold, [r["label"] for r in outputs[name]])
        binary[name] = classification_metrics(gold, [r["binary_label"] for r in outputs[name]])

    decided = [i for i, r in enumerate(outputs["full"]) if r["label"] != "neutral"]
    coverage = {
        "decided": len(decided),
        "correct_when_decided": sum(outputs["full"][i]["label"] == gold[i] for i in decided),
        "no_match": sum(not r["contributions"] for r in outputs["full"]),
        "cancelled": sum(bool(r["contributions"]) and r["score"] == 0 for r in outputs["full"]),
    }
    changes = Counter(improved=0, worsened=0, changed_between_errors=0, score_changed=0)
    errors = []
    for row, base, full in zip(rows, outputs["dictionary"], outputs["full"]):
        expected = row["label"]
        if base["score"] != full["score"]:
            changes["score_changed"] += 1
        if base["label"] != full["label"]:
            if full["label"] == expected:
                changes["improved"] += 1
            elif base["label"] == expected:
                changes["worsened"] += 1
            else:
                changes["changed_between_errors"] += 1
        # 유보된 리뷰도 남겨야 감성어 미검출과 점수 상쇄를 나중에 원문과 대조할 수 있다.
        if full["label"] != expected:
            errors.append({**row, "predicted": full["label"], "score": full["score"],
                           "binary_label": full["binary_label"], "baseline": base["label"],
                           "contributions": full["contributions"]})
    return {"settings": metrics, "binary_settings": binary, "coverage": coverage, "rule_changes": changes}, errors


def compare_training_sizes(training, test):
    if ({r["id"] for r in training} & {r["id"] for r in test}
            or {r["text"] for r in training} & {r["text"] for r in test}):
        raise ValueError("학습/평가 ID 또는 문장이 겹칩니다.")
    gold = [row["label"] for row in test]
    results = {}
    # 앞 10건은 100건에도 포함된다. 학습 자료를 늘리는 동안 채점에 쓰는 리뷰는 고정한다.
    for size in (10, 100, 1000):
        subset = training[:size]
        if len(subset) != size or Counter(r["label"] for r in subset) != dict.fromkeys(LABELS, size // 2):
            raise ValueError("학습 크기 또는 클래스 균형이 맞지 않습니다.")
        model = CentroidClassifier((r["text"], r["label"]) for r in subset)
        results[size] = classification_metrics(gold, [model.predict(r["text"]) for r in test])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    out = parser.parse_args().output_dir
    data = ROOT / "data"
    # 추출은 직접 표시한 정답과 대조한다. 두 감성 방식은 같은 영화평의 별점 레이블로 비교한다.
    extraction, extraction_errors = extraction_evaluation(read_jsonl(data / "extraction_gold.jsonl"))
    test = read_jsonl(data / "nsmc_test.jsonl")
    sentiment, sentiment_errors = sentiment_evaluation(test)
    comparison = compare_training_sizes(read_jsonl(data / "nsmc_train.jsonl"), test)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"extraction": extraction, "sentiment": sentiment, "tfidf": comparison}
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_jsonl(out / "extraction_errors.jsonl", extraction_errors)
    save_jsonl(out / "sentiment_errors.jsonl", sentiment_errors)
    print(f"정보 추출 {extraction['sentences']}문장, 오류 문장 {len(extraction_errors)}개")
    for name, metrics in sentiment["binary_settings"].items():
        abstaining = sentiment["settings"][name]
        print(f"{name:12} 이진 accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}"
              f" | 유보 포함 accuracy={abstaining['accuracy']:.4f} macro-F1={abstaining['macro_f1']:.4f}")
    for size, metrics in comparison.items():
        print(f"TF-IDF {size:4}건 accuracy={metrics['accuracy']:.4f} macro-F1={metrics['macro_f1']:.4f}")
    binary_errors = sum(r["label"] != r["binary_label"] for r in sentiment_errors)
    print(f"감성 이진 오분류 {binary_errors}개, 유보도 오답 처리 시 {len(sentiment_errors)}개 · 결과 폴더 {out}")


if __name__ == "__main__":
    main()
