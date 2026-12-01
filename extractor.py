"""Python 내장 re를 이용한 정보 추출, 정규화 및 개인정보 마스킹."""

import re
from datetime import date
from decimal import Decimal, localcontext
from urllib.parse import urlsplit, urlunsplit


# 도메인 라벨 양 끝의 하이픈을 제외하고, 최종 도메인은 2~63자 영문으로 제한한다.
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = rf"(?:{_LABEL}\.)+[a-z]{{2,63}}"
_ASCII_CASE = re.IGNORECASE | re.ASCII

# local은 @ 앞의 아이디(점은 두 구성요소 사이에서만 허용), domain은 @ 뒤의 도메인이다.
# 양끝 경계는 더 긴 식별자의 일부가 잘려 나오는 것을 줄인다. Min.Ji@EXAMPLE.COM → Min.Ji@example.com.
_LOCAL_PART = r"[a-z0-9_%+-]+(?:\.[a-z0-9_%+-]+)*"
_EMAIL = re.compile(
    rf"(?<![a-z0-9._%+@-])(?P<local>{_LOCAL_PART})@(?P<domain>{_DOMAIN})(?![a-z0-9_@-])",
    _ASCII_CASE,
)

# HTTP(S) 또는 www. 도메인과 선택적 포트·경로·쿼리·프래그먼트를 찾는다.
# (?:...)는 선택지를 묶고 (?=...)는 호스트·포트의 끝을 확인한다. 캡처 없이 전체 일치를 urlsplit에 넘긴다.
# www.Example.NET/Path?q=A → https://www.example.net/Path?q=A. 경로는 ASCII URI 문자만 허용한다.
_URL = re.compile(
    rf"(?<![a-z0-9_@-])(?:https?://{_DOMAIN}|www\.{_DOMAIN})"
    r"(?::[0-9]{1,5})?(?=$|[/?#\s<>\"'(){}\[\]]|[^\x00-\x7f]|[.,;!](?![a-z0-9-]))"
    r"(?:[/?#][a-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?",
    _ASCII_CASE,
)

# 국내 휴대폰·지역번호·인터넷 전화 등을 허용하며 +82 표기에서는 맨 앞의 0을 생략한다.
# area는 국내 접두 0을 뺀 식별번호, middle은 3~4자리, last는 끝 4자리다.
# 사이의 공백·점·하이픈은 캡처하지 않는다. +82 10 0000 0011 → 010-0000-0011.
_AREA = r"(?:2|1[016789]|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70|80)"
_PHONE = re.compile(
    rf"(?<![0-9A-Za-z+])(?:0|\+82[ .-]?)(?P<area>{_AREA})[ .-]?"
    r"(?P<middle>[0-9]{3,4})[ .-]?(?P<last>[0-9]{4})(?![0-9A-Za-z])"
)

# 연·월·일이 명시된 한글 날짜 또는 동일한 구분기호(-, /, .)를 쓰는 숫자 날짜만 받는다.
# year는 양쪽 형식이 공유한다. km·kd는 한글 형식의 월·일, m·d는 숫자 형식의 월·일이다.
# (?P=sep)는 처음 캡처한 구분기호를 다시 요구한다. 2024/2/29 → 2024-02-29, 2025/2/29 → 제외.
_DATE = re.compile(
    r"(?<![0-9])(?P<year>[0-9]{4})(?:"
    r"[ \t]*년[ \t]*(?P<km>[0-9]{1,2})[ \t]*월[ \t]*(?P<kd>[0-9]{1,2})[ \t]*일"
    r"|(?P<sep>[-/.])[ \t]*(?P<m>[0-9]{1,2})(?P=sep)[ \t]*(?P<d>[0-9]{1,2})"
    r")(?![0-9])"
)

# 쉼표는 천 단위 구분만 인정하며, 소수부를 별도로 허용한다.
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_DIGITS = {word: value for value, word in enumerate("영일이삼사오육칠팔구")}
_COEFFICIENT = rf"(?:{_NUMBER}|[{''.join(_DIGITS)}])"
# '1억 2천만'·'삼억 이천만'에 같은 자릿수 규칙을 적용한다. 한글은 단어 중간에서 시작하지 않는다.
_KOREAN_AMOUNT = (
    rf"(?:(?=[0-9])|(?<![가-힣]))(?=[0-9{''.join(_DIGITS)}천백십조억만])"
    rf"(?:(?:{_COEFFICIENT}[ \t]*)?[천백십조억만][ \t]*)*(?:{_COEFFICIENT})?"
)
# prefixed는 통화 기호·코드 뒤의 숫자다. 그중 won_prefix가 있으면 원화이며 뒤에 '원'도 허용한다.
# won은 '원' 앞의 단위식, dollars는 '달러'·'USD' 앞의 숫자다. 1억 2천만원 → KRW 120000000, $7.5 → USD "7.50".
_MONEY = re.compile(
    rf"(?<![0-9A-Za-z_])(?<![0-9][,.])(?:"
    rf"(?:(?P<won_prefix>₩|￦|KRW)|\$|USD)[ \t]*(?P<prefixed>{_NUMBER})(?![0-9]|[,.][0-9])"
    rf"(?(won_prefix)(?:[ \t]*원)?)"
    rf"|(?P<won>{_KOREAN_AMOUNT})[ \t]*원"
    rf"|(?P<dollars>{_NUMBER})[ \t]*(?:달러|USD\b)"
    rf")", _ASCII_CASE,
)
# 숫자·단위를 독립 토큰으로 읽어 '2천만'을 (2 × 1000) × 10000 순서로 계산한다.
_AMOUNT_TOKEN = re.compile(rf"{_COEFFICIENT}|[십백천만억조]")
_SMALL_UNITS = {"십": 10, "백": 100, "천": 1000}
_LARGE_UNITS = {"만": 10_000, "억": 100_000_000, "조": 1_000_000_000_000}


def _parse_won(expression):
    # '2만 3천 5원'에서 total은 '2만'을 환산한 20000, group은 '3천'을 환산한 3000,
    # number는 아직 단위를 만나지 않은 5다. 마지막에 셋을 더해 23005를 얻는다.
    total = Decimal(0)
    group = Decimal(0)
    number = None
    # 십·백·천, 만·억·조는 각각 큰 단위부터 읽는다. '만' 뒤에는 작은 단위를 다시 쓸 수 있다.
    last_small = 10_000
    last_large = float("inf")
    for token in _AMOUNT_TOKEN.findall(expression):
        if token in _SMALL_UNITS:
            unit = _SMALL_UNITS[token]
            if unit >= last_small:
                return None
            group += (number if number is not None else 1) * unit
            number = None
            last_small = unit
        elif token in _LARGE_UNITS:
            unit = _LARGE_UNITS[token]
            if unit >= last_large:
                return None
            if number is None and last_small == 10_000:
                group = 1
            total += (group + (number or 0)) * unit
            group, number = Decimal(0), None
            last_small, last_large = 10_000, unit
        elif token in _DIGITS:
            number = _DIGITS[token]
        else:
            number = Decimal(token.replace(",", ""))
    return total + group + (number or 0)


def _money_value(match):
    if match["won"] is not None:
        # '사원', '영원'처럼 일반어와 같은 한 자리 수사는 '사 원'처럼 원을 띄어 쓸 때만 인정한다.
        if match["won"] in _DIGITS and not match.group()[-2].isspace():
            return None
        with localcontext() as context:
            # 정수부가 매우 길거나 '조' 단위와 소수가 함께 있어도 중간 합계를 반올림하지 않는다.
            context.prec = max(context.prec, len(match["won"]) + 13)
            amount = _parse_won(match["won"])
        currency = "KRW"
    else:
        amount = Decimal((match["prefixed"] or match["dollars"]).replace(",", ""))
        currency = "KRW" if match["won_prefix"] is not None else "USD"
    if amount is None:
        return None
    # 달러 소수액은 센트 두 자리까지 표시하되 더 정밀한 입력을 반올림하지 않는다.
    if amount == amount.to_integral_value():
        value = int(amount)
    else:
        whole, fraction = format(amount, "f").split(".")
        fraction = fraction.rstrip("0")
        if currency == "USD":
            fraction = fraction.ljust(2, "0")
        value = f"{whole}.{fraction}"
    return {"currency": currency, "amount": value}


def _date_value(match):
    month = match["km"] or match["m"]
    day = match["kd"] or match["d"]
    try:
        return date(int(match["year"]), int(month), int(day)).isoformat()
    except ValueError:
        return None


def _phone_value(match):
    return f"0{match['area']}-{match['middle']}-{match['last']}"


def _email_value(match):
    return f"{match['local']}@{match['domain'].lower()}"


def _url_parts(match):
    raw = match.group().rstrip(".,;:!?'")
    # 괄호 자체가 있는 경로는 보존하고, 문장에서 URL을 감싼 닫는 괄호만 제외한다.
    while raw.endswith((")", "]")):
        close = raw[-1]
        opening = "(" if close == ")" else "["
        if raw.count(close) <= raw.count(opening):
            break
        raw = raw[:-1].rstrip(".,;:!?'")
    parts = urlsplit(f"https://{raw}" if raw.lower().startswith("www.") else raw)
    try:
        parts.port  # urllib가 포트 범위(0~65535)를 확인한다.
    except ValueError:
        return raw, None
    normalized = urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, parts.fragment)
    )
    return raw, normalized


def extract(text: str) -> list[dict]:
    """찾은 항목을 원문 순서로 반환한다. start는 포함, end는 제외하는 문자 인덱스다."""
    items = []
    # 각 유형의 정규식이 원문에서 후보를 찾으면, 짝지은 함수가 값을 검증하고 표기를 통일한다.
    # normalize가 None을 돌려준 후보는 빠진다. 통과한 후보는 원래 표기(raw)와 정규화한 값(value)을 함께 보관한다.
    for kind, pattern, normalize in (
        ("email", _EMAIL, _email_value), ("phone", _PHONE, _phone_value),
        ("date", _DATE, _date_value), ("money", _MONEY, _money_value),
    ):
        for match in pattern.finditer(text):
            value = normalize(match)
            if value is not None:
                items.append(dict(
                    kind=kind, raw=match.group(), start=match.start(), end=match.end(), value=value
                ))
    # URL은 문장 끝의 마침표 등을 떼면 원문 범위도 달라진다. 남은 raw의 길이로 끝 위치를 계산한다.
    for match in _URL.finditer(text):
        raw, value = _url_parts(match)
        if value is not None:
            items.append(dict(
                kind="url", raw=raw, start=match.start(), end=match.start() + len(raw), value=value
            ))
    # URL 경로에 들어간 날짜·이메일 등 중첩 후보는 바깥쪽 항목 하나로 나타낸다.
    # 시작 위치가 같으면 가장 긴 후보를 먼저 선택하고, 이미 선택한 범위와 겹치는 후보는 건너뛴다.
    result = []
    for item in sorted(items, key=lambda item: (item["start"], -item["end"])):
        if not result or item["start"] >= result[-1]["end"]:
            result.append(item)
    return result


# 주민등록번호는 생년월일(그룹 1)을 남기고 뒷자리(그룹 2)를 가린다. 000101-3000000 → 000101-*******.
_RESIDENT = re.compile(
    r"(?<![0-9])([0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01]))"
    r"[- ]?([0-9]{7})(?![0-9])"
)
# 카드번호의 그룹 1·5는 첫·끝 네 자리, 그룹 2~4는 구분자다. 0000-0000-0000-0000 → 0000-****-****-0000.
_CARD = re.compile(r"(?<![0-9])([0-9]{4})([- ]?)[0-9]{4}([- ]?)[0-9]{4}([- ]?)([0-9]{4})(?![0-9])")
# 도로명·건물번호에 선택적인 행정구역, 동·호수를 붙여 전체 일치를 가린다. 예시로 12-3 → [주소 비공개].
_ADDRESS = re.compile(
    r"(?<![가-힣A-Za-z0-9])(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)"
    r"(?:특별자치도|특별자치시|특별시|광역시|도|시)?[ \t]+)?"
    r"(?:[가-힣]{1,8}(?:도|시|군|구|읍|면)[ \t]+){0,3}"
    r"[가-힣A-Za-z0-9·.]+(?:대로|로|길)[ \t]+[0-9]+(?:-[0-9]+)?"
    # 건물번호 다음에 금액·기간·수량 단위가 붙은 '카드로 3만원' 등의 표현은 제외한다.
    r"(?![0-9]|[-.,][0-9]|[ \t]*(?:[십백천만억조]*원|개월|시간|일|분|초|개|명|건|회))"
    r"(?:[ \t]*,?[ \t]*[0-9]+동)?(?:[ \t]*,?[ \t]*[0-9]+호)?"
)


def mask_personal_info(text: str) -> str:
    """이메일·전화·주민등록번호·16자리 카드번호·도로명주소에 마스킹을 적용한다."""
    # sub는 원문에서 일치한 부분을 가린 새 문자열을 만든다. 그 문자열에 다음 규칙을 이어서 적용한다.
    text = _CARD.sub(r"\1\2****\3****\4\5", text)
    text = _RESIDENT.sub(r"\1-*******", text)
    text = _EMAIL.sub(lambda m: f"{m['local'][0]}***@{m['domain']}", text)
    text = _PHONE.sub(lambda m: f"0{m['area']}-{'*' * len(m['middle'])}-{m['last']}", text)
    return _ADDRESS.sub("[주소 비공개]", text)
