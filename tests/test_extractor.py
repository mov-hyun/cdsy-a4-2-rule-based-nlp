"""독립적인 합성 입력으로 정규화 값, 원문 범위와 마스킹을 점검한다."""

import unittest

from extractor import extract, mask_personal_info


class ExtractionTests(unittest.TestCase):
    def assert_extracted(self, text, expected):
        rows = extract(text)
        self.assertEqual([(r["kind"], r["raw"], r["value"]) for r in rows], expected)
        # 저장한 시작·끝 위치로 원문을 잘라서 실제로 추출한 문자열과 같은지 확인한다.
        previous_end = 0
        for row in rows:
            self.assertGreaterEqual(row["start"], previous_end)
            self.assertEqual(text[row["start"]:row["end"]], row["raw"])
            previous_end = row["end"]

    def test_emails(self):
        self.assert_extracted(
            "예시 Aa@EXAMPLE.NET과 (name.last@team.example.org), dev+qa@example.com.",
            [
                ("email", "Aa@EXAMPLE.NET", "Aa@example.net"),
                ("email", "name.last@team.example.org", "name.last@team.example.org"),
                ("email", "dev+qa@example.com", "dev+qa@example.com"),
            ],
        )

    def test_telephone_formats(self):
        for raw, expected in [
            ("010-0000-1234", "010-0000-1234"), ("02-000-9876", "02-000-9876"),
            ("031.0000.1234", "031-0000-1234"), ("07000004321", "070-0000-4321"),
            ("+82 10 0000 1234", "010-0000-1234"),
        ]:
            with self.subTest(raw=raw):
                self.assert_extracted(f"예시 회선 {raw}입니다.", [("phone", raw, expected)])

    def test_calendar_dates_and_invalid_dates(self):
        for raw in ["2024년 2월 29일", "2024/02/29", "2024-2-29", "2024. 2. 29"]:
            with self.subTest(raw=raw):
                self.assert_extracted(f"가상 주문일 {raw}", [("date", raw, "2024-02-29")])
        self.assert_extracted("2023-02-29, 2024/5-20, 2024년 4월 31일, 2024-00-11", [])

    def test_krw_and_usd(self):
        for raw, currency, expected in [
            ("10,500원", "KRW", 10500), ("1억 2천만원", "KRW", 120000000),
            ("2억 5천3백40만 700원", "KRW", 253400700),
            ("0.5만원", "KRW", 5000), ("₩2,700원", "KRW", 2700),
            ("$3.050", "USD", "3.05"), ("USD 1,100.00", "USD", 1100),
            ("9.01 달러", "USD", "9.01"),
            ("123456789012345678901234567890.75원", "KRW", "123456789012345678901234567890.75"),
        ]:
            with self.subTest(raw=raw):
                self.assert_extracted(
                    f"가상 결제액 {raw}입니다.", [("money", raw, {"currency": currency, "amount": expected})]
                )

    def test_urls_and_trailing_punctuation(self):
        self.assert_extracted(
            "HTTP://Example.NET 또는 www.example.org/A?x=1&y=2와 (https://sub.example.com/a(b)).",
            [
                ("url", "HTTP://Example.NET", "http://example.net"),
                ("url", "www.example.org/A?x=1&y=2", "https://www.example.org/A?x=1&y=2"),
                ("url", "https://sub.example.com/a(b)", "https://sub.example.com/a(b)"),
            ],
        )

    def test_usd_decimal_precision(self):
        for raw, amount in [
            ("$7.5", "7.50"), ("7.500 달러", "7.50"), ("USD 0.010", "0.01"),
            ("$1.001200", "1.0012"), ("$100.000", 100),
        ]:
            with self.subTest(raw=raw):
                self.assert_extracted(raw, [("money", raw, {"currency": "USD", "amount": amount})])

    def test_sino_korean_amounts_and_word_boundaries(self):
        for raw, amount in [
            ("삼억 사백오십육만 칠천팔백구십원", 304567890),
            ("일만 이천삼백 원", 12300), ("육억 5천만 원", 650000000), ("팔 원", 8),
        ]:
            with self.subTest(raw=raw):
                self.assert_extracted(
                    f"금액은 {raw}입니다.", [("money", raw, {"currency": "KRW", "amount": amount})]
                )
        self.assert_extracted("삼성사원, 견습사원, 신입 사원, 영원, 지원, 인원", [])

    def test_www_redirect_url_has_a_scheme_even_when_query_contains_https(self):
        rows = extract("www.example.org/go?next=https://example.net/Help")
        self.assertEqual(rows[0]["value"], "https://www.example.org/go?next=https://example.net/Help")

    def test_invalid_url_ports_do_not_produce_host_prefix_matches(self):
        for raw in [
            "https://qa.example.org:123456/doc", "http://www.example.org:abc",
            "www.team.example.org:80x/path", "https://example.net:65536/",
            "https://example.net:/wrong", "https://example.net:80.5/foo",
            "https://example.net:80%2F/a", "https://example.net:80@node",
        ]:
            with self.subTest(raw=raw):
                self.assert_extracted(raw, [])
        valid = "https://qa.example.org:65535/a"
        self.assert_extracted(valid, [("url", valid, valid)])

    def test_overlaps_repeats_and_unicode_positions(self):
        url = "https://example.com/2025-11-30?mail=qa@example.org"
        text = f"📎 {url} / 3,000원 / qa@example.org, 3,000원"
        self.assert_extracted(text, [
            ("url", url, url), ("money", "3,000원", {"currency": "KRW", "amount": 3000}),
            ("email", "qa@example.org", "qa@example.org"),
            ("money", "3,000원", {"currency": "KRW", "amount": 3000}),
        ])
        self.assertEqual(extract(text)[0]["start"], 2)

    def test_empty_and_invalid_inputs(self):
        self.assert_extracted("", [])
        self.assert_extracted("name..bad@example.net / 12,34원 / 12301000001234 / https:// 단순 문의", [])


class MaskTests(unittest.TestCase):
    def test_quantities_after_korean_particles_are_not_road_addresses(self):
        text = "앞으로 10일 동안 카드로 3만원, 추가로 100원을 결제합니다."
        self.assertEqual(mask_personal_info(text), text)

    def test_each_synthetic_identifier(self):
        for raw, masked in [
            ("qa@example.com", "q***@example.com"),
            ("010-0000-0000", "010-****-0000"),
            ("+82 2 000 0000", "02-***-0000"),
            ("000101-3000000", "000101-*******"),
            ("0000-0000-0000-0000", "0000-****-****-0000"),
            ("0000 0000 0000 0000", "0000 **** **** 0000"),
            ("0000000000000000", "0000********0000"),
            ("서울특별시 예시구 가상로 12-3, 101동 202호", "[주소 비공개]"),
            ("모형대로12길 15", "[주소 비공개]"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(mask_personal_info(f"테스트: {raw}입니다."), f"테스트: {masked}입니다.")

    def test_mask_is_repeatable_and_leaves_other_entities_intact(self):
        text = "2024-02-29 가상로 11, 010-0000-1234, qa@example.org, $1.25"
        expected = "2024-02-29 [주소 비공개], 010-****-1234, q***@example.org, $1.25"
        self.assertEqual(mask_personal_info(text), expected)
        self.assertEqual(mask_personal_info(expected), expected)


if __name__ == "__main__":
    unittest.main()
