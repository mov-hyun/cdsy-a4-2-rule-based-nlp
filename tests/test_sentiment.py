import csv
import unittest

from sentiment import LEXICON_PATH, analyze, analyze_aspects


class SentimentTests(unittest.TestCase):
    def test_dictionary_contains_unique_words_and_domain_entries(self):
        with LEXICON_PATH.open(encoding="utf-8", newline="") as stream:
            entries = list(csv.DictReader(stream, delimiter="\t"))
        self.assertGreaterEqual(len({entry["term"] for entry in entries}), 200)
        self.assertEqual(len({entry["term"] for entry in entries}), len(entries))
        self.assertGreaterEqual(sum(entry["domain"] == "film" for entry in entries), 30)
        self.assertTrue(all(int(entry["score"]) in {-3, -2, -1, 1, 2, 3} for entry in entries))

    def test_assignment_example_with_explanation(self):
        result = analyze("이 식당은 정말 맛있지 않았어요")
        self.assertEqual(result["label"], "negative")
        self.assertEqual(result["score"], -3)
        evidence, = result["contributions"]
        self.assertEqual(evidence["term"], "맛있다")
        self.assertEqual(evidence["negations"], ["않았어요"])
        self.assertEqual(evidence["intensifiers"], ["정말"])
        self.assertEqual(evidence["multiplier"], 1.5)

    def test_independent_ablation(self):
        sentence = "정말 맛있지 않았어요"
        # 같은 문장에서 두 규칙을 따로 켜 봐야 부호가 바뀐 이유와 감정이 강해진 이유를 구별할 수 있다.
        modes = [(False, False, 2), (False, True, 3), (True, False, -2), (True, True, -3)]
        for negation, intensity, expected in modes:
            with self.subTest(negation=negation, intensity=intensity):
                result = analyze(sentence, use_negation=negation, use_intensity=intensity)
                self.assertEqual(result["score"], expected)

    def test_prefix_negation_and_lexical_boundaries(self):
        for text in ("안 좋았어요", "안좋았어요", "못 추천해요"):
            with self.subTest(text=text):
                self.assertLess(analyze(text)["score"], 0)
        self.assertGreater(analyze("안전하다")["score"], 0)
        self.assertEqual(analyze("좋아요금제에 가입했다")["score"], 0)
        self.assertEqual(analyze("정말! 좋다")["score"], 2)

    def test_double_negation(self):
        for text in ("안 좋지 않다", "좋지 않지는 않았어요", "추천하지 않을 수 없었다",
                     "감탄하지 않을 수 없다"):
            with self.subTest(text=text):
                result = analyze(text)
                self.assertEqual(result["score"], 2)
                self.assertEqual(len(result["contributions"][0]["negations"]), 2)

    def test_scope_of_secondary_predicate(self):
        cases = {"최고는 아니었다": -3, "감동이 없어요": -3, "문제가 없었다": 1,
                 "추천하고 싶지 않다": -2, "추천할 수 없어요": -2}
        for text, score in cases.items():
            with self.subTest(text=text):
                self.assertEqual(analyze(text)["score"], score)

    def test_inflected_and_spaced_entries(self):
        for text in ("정말 흥미로웠어요", "영상이 예뻤다", "배송은 빨랐습니다", "잘 만들었다"):
            with self.subTest(text=text):
                self.assertGreater(analyze(text)["score"], 0)
        self.assertEqual(analyze("재미가 없었어요")["score"], -2)
        self.assertEqual(analyze("재미가 없지 않다")["score"], 2)

    def test_no_match_and_canceling_scores(self):
        for text in ("", "   ", "어제 영화를 봤다", "좋아요. 싫어요."):
            with self.subTest(text=text):
                self.assertEqual(analyze(text)["label"], "neutral")

    def test_binary_label_has_fixed_negative_tie_break(self):
        for text, expected in (("좋다", "positive"), ("나쁘다", "negative"),
                               ("좋지만 나쁘다", "negative"), ("모르는 단어", "negative")):
            with self.subTest(text=text):
                self.assertEqual(analyze(text)["binary_label"], expected)

    def test_aspects_keep_separate_polarities(self):
        result = analyze_aspects("음식은 맛있는데 가격이 비싸요")
        self.assertEqual(result["음식"]["label"], "positive")
        self.assertEqual(result["가격"]["label"], "negative")
        self.assertEqual(result["가격"]["evidence"][0]["term"], "비싸다")

    def test_aspects_in_one_clause_and_unanchored_clause(self):
        result = analyze_aspects("배달은 매우 빨랐고 응대는 무례했어요. 아쉬웠다.")
        self.assertEqual(result["배송"]["score"], 3)
        self.assertEqual(result["서비스"]["score"], -2)
        self.assertEqual(analyze_aspects("진짜 재미있었다"), {})


if __name__ == "__main__":
    unittest.main()
