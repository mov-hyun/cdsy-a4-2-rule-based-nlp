"""문자 2~4-gram TF-IDF와 클래스 중심의 코사인 유사도로 영화평을 분류한다."""

import math
from collections import Counter


def ngrams(text):
    text = " ".join(text.casefold().split())
    # 예를 들어 ‘재밌어요’에서 두 글자 조각 ‘재밌’, ‘밌어’, ‘어요’를 얻는다. 세·네 글자도 함께 센다.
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
        # DF는 그 조각이 나온 학습 리뷰 수다. 한 리뷰에서 여러 번 나와도 한 번만 센다.
        for terms, _ in counts:
            df.update(terms.keys())
        # 여러 리뷰에 두루 등장하는 조각은 IDF가 낮고, 드문 조각은 높은 가중치를 받는다.
        self.idf = {term: math.log((1 + len(counts)) / (1 + freq)) + 1 for term, freq in df.items()}
        sums = {label: Counter() for label in self.priors}
        for terms, label in counts:
            sums[label].update(self.vector(terms))
        # 코사인 비교 시 각 합계 벡터와 그 클래스 평균 벡터의 방향은 같다.
        self.centroids = {label: unit_vector(weights) for label, weights in sums.items()}

    def vector(self, counts):
        # 한 리뷰 안의 반복 횟수는 로그로 완화한다. 학습 때 IDF를 구한 조각만 점수에 사용한다.
        return unit_vector({
            term: (1 + math.log(freq)) * self.idf[term]
            for term, freq in counts.items() if term in self.idf
        })

    def predict(self, text):
        query = self.vector(ngrams(text))
        # 길이 1로 맞춘 벡터끼리는 내적이 코사인 유사도다. 아는 조각이 없으면 두 점수가 모두 0이다.
        scores = {label: sum(weight * center.get(term, 0) for term, weight in query.items())
                  for label, center in self.centroids.items()}
        # 동점은 학습 다수 클래스, 빈도까지 같으면 negative로 결정한다.
        return max(scores, key=lambda label: (scores[label], self.priors[label], label == "negative"))
