"""고정된 NSMC 원본 두 파일에서 공식 분할을 유지한 균형 표본을 추출한다."""

import argparse
import csv
import hashlib
import itertools
import json
import unicodedata
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SPLITS = {
    "train": (1000, "e03b7d14e9e41be8d464a28057cd25d7396c53e67aa7fd5f7e552c59b0ee2940"),
    "test": (400, "8ac9f64052f11dbf6ae0acb5e038f03d90a76f0eda7820cfb3a92d02edfcebda"),
}


def content_key(text):
    # 띄어쓰기나 대소문자만 다른 리뷰를 찾기 위한 비교값이다. 저장할 때는 원문을 사용한다.
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def sample(source_dir, output_dir):
    splits = {}
    occurrences = Counter()
    ids = Counter()
    # 학습·시험 파일을 모두 살펴야 한쪽에 나온 리뷰가 다른 쪽에서 다시 평가되는 경우도 걸러낼 수 있다.
    for split, (_, checksum) in SPLITS.items():
        path = source_dir / f"ratings_{split}.txt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"원본 체크섬 불일치: {path}")
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))
        splits[split] = rows
        occurrences.update(content_key(row["document"]) for row in rows)
        ids.update(row["id"] for row in rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, (size, _) in SPLITS.items():
        pools = {"0": [], "1": []}
        for row in splits[split]:
            key = content_key(row["document"])
            if key and occurrences[key] == 1 and ids[row["id"]] == 1:
                # 고정된 문자열과 리뷰 ID로 순서를 정하므로 다시 실행해도 같은 리뷰가 뽑힌다.
                rank = hashlib.sha256(("codyssey-a4-2:" + row["id"]).encode()).hexdigest()
                pools[row["label"]].append((rank, row))
        groups = [sorted(pool, key=lambda item: item[0])[:size // 2] for pool in pools.values()]
        if any(len(group) != size // 2 for group in groups):
            raise ValueError("레이블별 표본 수가 부족합니다.")
        with (output_dir / f"nsmc_{split}.jsonl").open("w", encoding="utf-8") as out:
            # 부정·긍정 리뷰를 번갈아 저장해야 평가 코드가 앞에서 10개만 읽어도 각각 5개가 된다.
            for _, row in itertools.chain.from_iterable(zip(*groups)):
                record = dict(id=row["id"], text=row["document"],
                              label="positive" if row["label"] == "1" else "negative")
                print(json.dumps(record, ensure_ascii=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="ratings_train.txt와 ratings_test.txt가 있는 폴더")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    sample(args.source_dir, args.output_dir)
