"""평가 JSON으로 README 학습량 비교 그림을 다시 그린다 (선택 의존성: matplotlib)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    results = Path(__file__).resolve().parents[1] / "results"
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    # 두 방식 모두 같은 시험 리뷰에서 얻은 이진 정확도를 꺼낸다. 사전 방식은 학습량에 따라 변하지 않아 수평선이 된다.
    sizes = sorted(map(int, metrics["tfidf"]))
    scores = [metrics["tfidf"][str(n)]["accuracy"] for n in sizes]
    rule = metrics["sentiment"]["binary_settings"]["full"]["accuracy"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    # 가로축 한 칸이 학습량 10배에 해당하므로 10·100·1,000건을 같은 간격으로 비교할 수 있다.
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.minorticks_off()
    ax.set(xlim=(7, 1450), ylim=(0.40, 0.86), xlabel="Labeled training reviews",
           ylabel="Accuracy on 400 held-out reviews")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#e1e5ea", linewidth=0.8)
    ax.axhline(rule, linestyle="--", color="#aa491f", label=f"Fixed lexicon and rules ({rule:.2%})")
    ax.plot(sizes, scores, "o-", color="#1d647c", linewidth=2.5, label="TF-IDF nearest centroid")
    for size, value in zip(sizes, scores):
        ax.annotate(f"{value:.2%}", (size, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", color="#17465b")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(results / "learning_curve.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
