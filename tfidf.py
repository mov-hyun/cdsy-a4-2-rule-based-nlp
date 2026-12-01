"""문자 2~4-gram TF-IDF와 클래스 중심의 코사인 유사도로 영화평을 분류한다."""

import math
from collections import Counter


def ngrams(text):
    text = " ".join(text.casefold().split())
    return Counter(text[i:i + n] for n in (2, 3, 4) for i in range(len(text) - n + 1))


def unit_vector(weights):
    norm = math.sqrt(sum(value * value for value in weights.values()))
    return {term: value / norm for term, value in weights.items()} if norm else {}


class CentroidClassifier:
    def __init__(self, training):
        training = list(training)
        self.priors = Counter(label for _, label in training)
        if set(self.priors) != {"positive", "negative"}:
            raise ValueError("두 레이블 모두 학습 예시가 필요합니다.")
        counts = [(ngrams(text), label) for text, label in training]
        df = Counter()
        for terms, _ in counts:
            df.update(terms.keys())
        self.idf = {term: math.log((1 + len(counts)) / (1 + freq)) + 1 for term, freq in df.items()}
        sums = {label: Counter() for label in self.priors}
        for terms, label in counts:
            sums[label].update(self.vector(terms))
        # 코사인 비교 시 각 합계 벡터와 그 클래스 평균 벡터의 방향은 같다.
        self.centroids = {label: unit_vector(weights) for label, weights in sums.items()}

    def vector(self, counts):
        return unit_vector({
            term: (1 + math.log(freq)) * self.idf[term]
            for term, freq in counts.items() if term in self.idf
        })

    def predict(self, text):
        query = self.vector(ngrams(text))
        scores = {label: sum(weight * center.get(term, 0) for term, weight in query.items())
                  for label, center in self.centroids.items()}
        # 동점은 학습 다수 클래스, 빈도까지 같으면 negative로 결정한다.
        return max(scores, key=lambda label: (scores[label], self.priors[label], label == "negative"))
