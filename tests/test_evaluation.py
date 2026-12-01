import unittest

from evaluate import classification_metrics, match_entities, sentiment_evaluation
from tfidf import CentroidClassifier


class EvaluationTests(unittest.TestCase):
    def test_abstaining_counts_as_incorrect_for_both_gold_classes(self):
        result = classification_metrics(
            ["positive", "positive", "negative", "negative"],
            ["positive", "neutral", "positive", "negative"],
        )
        # 네 문장 중 정답은 둘이다. 긍정 F1은 1/2, 부정 F1은 2/3이므로 두 값을 같은 비중으로 평균낸다.
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (0.5 + 2 / 3) / 2)
        self.assertEqual(result["confusion"]["positive"]["neutral"], 1)

    def test_report_separates_no_evidence_from_opposing_evidence(self):
        rows = [
            dict(id="a", text="어제 오후 세 시.", label="negative"),
            dict(id="b", text="최고 망작", label="negative"),
            dict(id="c", text="최고!", label="positive"),
        ]
        report, errors = sentiment_evaluation(rows)
        self.assertEqual(report["coverage"]["no_match"], 1)
        self.assertEqual(report["coverage"]["cancelled"], 1)
        self.assertEqual(report["coverage"]["decided"], 1)
        self.assertEqual(report["binary_settings"]["full"]["accuracy"], 1)
        self.assertEqual(len(errors), 2)

    def test_span_and_normalized_value_must_match(self):
        entity = dict(kind="money", raw="$25", start=4, end=7,
                      value={"currency": "USD", "amount": 25})
        wrong_currency = dict(entity, value={"currency": "KRW", "amount": 25})
        shifted = dict(entity, start=5, end=8)
        tp, fp, fn = match_entities([entity, shifted], [entity, wrong_currency])
        self.assertEqual((tp, fp, fn), ([entity], [wrong_currency], [shifted]))

    def test_statistics_learn_from_training_and_work_on_inflected_reviews(self):
        model = CentroidClassifier([("감동적인 장면", "positive"), ("끔찍한 장면", "negative")])
        self.assertEqual(model.predict("너무 감동적"), "positive")
        self.assertEqual(model.predict("정말 끔찍하다"), "negative")


if __name__ == "__main__":
    unittest.main()
