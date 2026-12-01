"""직접 작성한 한국어 사전으로 문장과 속성별 감성 점수를 계산한다."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

LEXICON_PATH = Path(__file__).resolve().parent / "data" / "lexicon.tsv"

# 한글 어절, 영문 단어, 숫자, 한글 자모와 개별 문장부호를 토큰으로 보존한다.
# 문장부호를 남겨 '정말! 좋다'에서 앞 문장의 강조가 다음 단어로 번지지 않게 한다.
TOKEN_PATTERN = re.compile(r"[가-힣]+|[a-zA-Z]+|[0-9]+|[ㄱ-ㅎㅏ-ㅣ]+|[^\s]")
# 강한 구두점, 독립 접속사와 대조 어미 끝에서 절을 나눈다. 어미는 앞 절에 남긴다.
CLAUSE_BOUNDARY = re.compile(
    r"[,，;.!?。！？…\n]+|\s+(?:하지만|그러나|그런데|반면에?|반대로)\s+"
    r"|(?<=지만)\s+|(?<=는데)\s+|(?<=은데)\s+|(?<=던데)\s+"
)
PARTICLES = {""} | set(
    "이 가 은 는 을 를 로 으로 과 와 하고 도 만 까지 부터 에 에서 에도 보다 처럼 "
    "은요 는요 이랑 랑 이나 나 이라도 라도 이야 야 이네 네 이네요 이군요 이고 "
    "이라고 라고 이라서 라서 이면 면 이다 다 입니다 입니까 이에요 예요 이거든요 "
    "이었다 이었어요 이었습니다 였다 였어요 였습니다 임 인 인데 이지만 지만".split()
)
# 자유로운 부분 문자열 대조 대신 사전에 실린 어간 뒤의 완전한 어미만 허용한다.
ENDINGS = set(
    "다 요 아 어 아요 어요 여요 지 죠 지요 지만 지는 진 지도 지가 지를 든 "
    "네요 네 군 군요 구나 구만 고 고요 고도 거나 게 게도 기 기가 기는 긴 기도 "
    "기를 기에 기까지 길래 거든 거든요 더라 더라고 더라고요 더군 더군요 더니 "
    "던 던데 던데요 더라도 나 니 니까 으니 으니까 으며 면 으면 며 지만요 "
    "아도 어도 아서 어서 서 서요 서도 는 는데 는데요 은 은데 은데요 ㄴ데 데 데요 "
    "은지 는지 을 을수록 을지도 길 을까 을까요 을지 을지라도 음 는구나 는군요 "
    "구나 라 라서 다는 다고 다고요 다니 다니요 답니다 다네요 습니다 습니까 "
    "니다 니다만 니까요 니까 봐 드라 드라고요 잖아 잖아요 냐 냐고".split()
)
PREFINALS = ("았", "었", "였", "겠", "셨", "았었", "었었", "았겠", "었겠")
# '좋았어요'의 '았어요'처럼 시제·높임 표현과 끝 어미가 붙는 조합도 만들어 둔다.
PREDICATE_SUFFIXES = ENDINGS | {
    prefix + ending for prefix in PREFINALS for ending in ENDINGS | {""}
}
NOMINAL_HADA = set(
    "만족 불만족 안심 감사 성공 도움 추천 기대 감탄 칭찬 응원 실망 후회 분노 오해 "
    "낭비 감동 몰입 호평 혹평 해결 신뢰 무시 불편 불안 장점 불쾌".split()
)
INTENSITY = {
    "정말": 1.5, "정말로": 1.5, "너무": 1.5, "너무나": 1.5,
    "매우": 1.5, "아주": 1.5, "진짜": 1.5, "굉장히": 1.5, "엄청": 1.5,
    "엄청나게": 1.5, "무척": 1.5, "완전": 1.5, "완전히": 1.5, "상당히": 1.5,
    "몹시": 1.5, "참": 1.25, "꽤": 1.25, "가장": 1.5, "훨씬": 1.5,
    "전혀": 1.5, "하나도": 1.5, "조금": 0.5, "약간": 0.5, "살짝": 0.5,
}
FRONT_NEGATORS = {"안", "못"}
NEGATIVE_LINKS = ("지", "지는", "진", "지도", "지가", "지를")
COMPOUND_HEADS = {
    "맛", "재미", "개연성", "어이", "어처구니", "소름", "감명", "인상", "쓸모", "잘", "볼"
}
ABSENCE_HEADS = {"감동", "장점", "단점", "불만", "짜증", "문제", "오류", "결함", "몰입감", "긴장감", "후회"}
ASPECT_WORDS = {
    "음식": {"음식", "맛", "요리", "메뉴", "국물", "면발", "고기", "반찬"},
    "가격": {"가격", "요금", "비용", "금액", "가성비"},
    "배송": {"배송", "배달", "포장", "택배"},
    "서비스": {"서비스", "응대", "상담", "직원", "응답"},
    "스토리": {"스토리", "줄거리", "이야기", "서사", "각본", "전개"},
    "연기": {"연기", "배우", "캐스팅"},
    "연출": {"연출", "편집", "구성"},
    "영상": {"영상", "화면", "촬영", "색감", "영상미"},
    "음악": {"음악", "음향", "사운드", "배경음악"},
}


@dataclass(frozen=True)
class Entry:
    term: str
    score: int


def _forms(term: str, aliases: str):
    """표제어마다 어간·축약형 또는 명사형과 가능한 접미사 집합을 연결한다."""
    is_predicate = term.endswith("다")
    suffixes = PREDICATE_SUFFIXES if is_predicate else PARTICLES
    yield term, set()
    yield term.removesuffix("다") if is_predicate else term, suffixes
    for alias in filter(None, aliases.split("|")):
        yield alias, suffixes
    if term.endswith("하다"):
        # '만족하다' 한 행으로 명사 '만족이'와 활용형 '만족했어요'를 모두 찾게 한다.
        noun = term[:-2]
        if noun in NOMINAL_HADA:
            yield noun, PARTICLES
        for form in ("해", "했", "한", "할", "함", "합"):
            yield noun + form, PREDICATE_SUFFIXES


@lru_cache(maxsize=1)
def _lexicon():
    # 처음 읽을 때 '나빴' 같은 활용형을 표제어·점수에 연결해 두고 다음 문장에서도 재사용한다.
    words = {}
    with LEXICON_PATH.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            entry = Entry(row["term"], int(row["score"]))
            for form, suffixes in _forms(entry.term, row["aliases"]):
                words.setdefault(form, []).append((entry, suffixes))
    return words, max(map(len, words))


def _lookup(word: str):
    words, max_length = _lexicon()
    # 긴 후보부터 찾는다. '나빴어요'는 '나빴'을 찾고 남은 '어요'가 허용된 어미인지 확인한다.
    for stop in range(min(len(word), max_length), 0, -1):
        suffix = word[stop:]
        for entry, endings in words.get(word[:stop], ()):
            if not suffix or suffix in endings:
                return entry
    return None


def _tokens(text: str) -> list[str]:
    tokens = []
    for word in TOKEN_PATTERN.findall(text):
        # 붙여 쓴 '안좋다'도 분리한다. '안전하다'처럼 완전한 표제어를 우선한다.
        if word[:1] in FRONT_NEGATORS and not _lookup(word) and _lookup(word[1:]):
            tokens.extend((word[0], word[1:]))
        else:
            tokens.append(word)
    return tokens


def _head(word: str, choices: set[str]) -> str | None:
    for candidate in choices:
        if word.startswith(candidate) and word[len(candidate):] in PARTICLES:
            return candidate
    return None


def _entry_at(tokens: list[str], i: int):
    # '재미가 없어요'를 같은 뜻의 한 단어 '재미없다'로 해석해 두 번 세지 않는다.
    if i + 1 < len(tokens):
        first = _head(tokens[i], COMPOUND_HEADS)
        if first:
            combined = _lookup(first + tokens[i + 1])
            if combined:
                return combined, i + 1
    return _lookup(tokens[i]), i


def _begins_with_form(word: str, forms: tuple[str, ...]) -> bool:
    return any(
        word.startswith(form) and (
            len(word) == len(form) or word[len(form):] in PREDICATE_SUFFIXES
        )
        for form in forms
    )


def _ends_in_rieul(word: str) -> bool:
    """'-을 수 없다', '추천할 수 없다'에 쓰인 종성 ㄹ을 확인한다."""
    # 한글 음절 코드에서 받침은 28가지 순서로 반복되며, 첫 음절 '가'를 기준으로 ㄹ은 8번이다.
    return "가" <= word[-1] <= "힣" and (ord(word[-1]) - ord("가")) % 28 == 8


def _next_negations(tokens: list[str], last: int) -> list[str]:
    negations = []
    # '감탄하지 않을 수 없다'에서는 '않을'을 찾은 자리에서 다시 오른쪽을 살펴 '수 없다'까지 센다.
    while last + 1 < len(tokens):
        next_word = tokens[last + 1]
        if _ends_in_rieul(tokens[last]) and next_word == "수" and last + 2 < len(tokens):
            if _begins_with_form(tokens[last + 2], ("없",)):
                negations.append("수 " + tokens[last + 2])
                last += 2
                continue
        # '추천하고 싶지 않다'에서 '고 싶지'는 뒤의 부정과 본동사를 연결한다.
        if tokens[last].endswith("고") and next_word in {"싶지", "싶지는", "싶진"}:
            last += 1
            continue
        linked = tokens[last].endswith(NEGATIVE_LINKS) and _begins_with_form(
            next_word, ("않", "못하", "못해", "못했", "못합", "못한")
        )
        nominal = _begins_with_form(next_word, ("아니", "아닌", "아녔", "아닙"))
        absent = _head(tokens[last], ABSENCE_HEADS) and _begins_with_form(next_word, ("없",))
        if not (linked or nominal or absent):
            break
        negations.append(next_word)
        last += 1
    return negations


def _label(score: float) -> str:
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def analyze(text: str, *, use_negation=True, use_intensity=True) -> dict:
    """감성 단어별 기여도와 합계를 반환한다. 합이 0이면 neutral(판단 유보)이다."""
    tokens = _tokens(text)
    contributions = []
    i = 0
    # 문장을 왼쪽부터 읽는다. 감성 표현을 찾으면 i는 그 첫 토큰, last는 끝 토큰을 가리킨다.
    while i < len(tokens):
        entry, last = _entry_at(tokens, i)
        if entry is None:
            i += 1
            continue

        negations = []
        intensifiers = []
        multiplier = 1.0
        # 바로 앞에서 연속한 수식어만 모은다. 일반 단어·문장부호에서 멈춘다.
        left = i - 1
        while left >= 0 and (tokens[left] in FRONT_NEGATORS or tokens[left] in INTENSITY):
            word = tokens[left]
            if use_negation and word in FRONT_NEGATORS:
                negations.insert(0, word)
            if use_intensity and word in INTENSITY:
                intensifiers.insert(0, word)
                multiplier *= INTENSITY[word]
                # 반복 강조나 완화가 기본 점수를 지나치게 확대·축소하지 않게 제한한다.
                multiplier = max(0.25, min(3.0, multiplier))
            left -= 1
        if use_negation:
            negations.extend(_next_negations(tokens, last))
        # 앞뒤 부정을 합쳐 홀수 번이면 부호를 뒤집고, 짝수 번이면 사전의 부호를 유지한다.
        polarity = -1 if len(negations) % 2 else 1
        # '정말 맛있지 않았어요'의 기여도는 +2 × (−1) × 1.5 = −3이다. 계산 근거도 함께 남긴다.
        contributions.append({
            "index": i, "token": " ".join(tokens[i:last + 1]), "term": entry.term,
            "base_score": entry.score, "negations": negations, "intensifiers": intensifiers,
            "multiplier": multiplier, "score": entry.score * polarity * multiplier,
        })
        i = last + 1

    total = sum((item["score"] for item in contributions), 0.0)
    # 근거가 없거나 긍정·부정이 상쇄되면 합계가 0이다. 이진 평가에서는 동점을 부정으로 정한다.
    return {
        "score": total, "label": _label(total),
        "binary_label": "positive" if total > 0 else "negative",
        "tokens": tokens, "contributions": contributions,
    }


def analyze_aspects(text: str) -> dict:
    """절 안의 명시된 속성과 감성 근거를 연결한다. 같은 속성은 문장 전체에서 합산한다."""
    aspects = {}
    for clause in CLAUSE_BOUNDARY.split(text):
        result = analyze(clause)
        # '배달은'을 만나면 토큰 위치와 대표 속성 '배송'을 짝지어 이후 감성어를 연결한다.
        anchors = []
        for i, word in enumerate(result["tokens"]):
            for aspect, synonyms in ASPECT_WORDS.items():
                if _head(word, synonyms):
                    anchors.append((i, aspect))
                    aspects.setdefault(aspect, {"score": 0.0, "label": "neutral", "evidence": []})
                    break
        if not anchors:
            continue
        for item in result["contributions"]:
            # 가장 가까운 선행 속성을 우선한다. 선행 속성이 없는 '비싼 가격'은 첫 속성에 배정한다.
            aspect = next((name for i, name in reversed(anchors) if i <= item["index"]), anchors[0][1])
            bucket = aspects[aspect]
            bucket["score"] += item["score"]
            bucket["label"] = _label(bucket["score"])
            bucket["evidence"].append({"clause": clause.strip(), **item})
    return aspects
