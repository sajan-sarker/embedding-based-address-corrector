"""Field and post code extraction from raw (often OCR-damaged) Bangla NID addresses.

The address is first split into parts (`address_parts`): at commas, at "।" / ";", after a 4-digit post
code that is directly followed by a name (OCR often drops that comma: "ডাকঘর: গাছুয়া - ৪৩০০ সন্দ্বীপ,
চট্টগ্রাম" -> "ডাকঘর: গাছুয়া - ৪৩০০" | "সন্দ্বীপ" | "চট্টগ্রাম"), and before a print footer
("মূদ্রণ: ০১"). Fields are then read from their "label: value", by position, or (post office) from the
name in front of the post code.
"""

import re
from dataclasses import dataclass

# Bangla letters and signs, without the Bangla digits ০-৯ (U+09E6-U+09EF)
LETTERS = "ঀ-৥ৰ-৿"
NON_LETTERS = re.compile(rf"[^{LETTERS}]+")
# From the first to the last Bangla letter: trims post codes, dashes and punctuation around a name
CORE = re.compile(rf"[{LETTERS}](?:.*[{LETTERS}])?")
# Comma-separated address parts that name a local government unit rather than a thana,
# e.g. "ঢাকা উত্তর সিটি করপোরেশন" or "সাভার পৌরসভা" between the thana and the district in NID addresses
# (OCR variants too: "করপোঁরেশন", "থিটি কর্পোরেশন", "পৌর সভা")
LOCAL_GOVERNMENT = re.compile(r"সিটি\s*ক|কর্?পোঁ?রেশন|পৌর\s*সভা")
# City corporations are named after their district (a pourashava after a town)
CITY_CORPORATION = re.compile(r"সিটি\s*ক|কর্?পোঁ?রেশন")

BANGLA_DIGITS = "০১২৩৪৫৬৭৮৯"
DIGIT = "০-৯"
POST_CODE_LENGTH = 4
# Characters that separate address parts
SEPARATORS = re.compile(r"[,।;]")
# A post code directly followed by a name: the part ends after the code
CODE_THEN_NAME = re.compile(rf"(?<![{DIGIT}])[{DIGIT}]{{4}}(?![{DIGIT}])[\s.\-–]*(?=[{LETTERS}])")
# Print footer of NID cards, "মূদ্রণ: ০১": not part of the address
FOOTER = re.compile(r"ম[ুূ]দ্র[ণন]\s*:")


def clean_text(text: str) -> str:
    # Keep Bangla letters only; digits, dashes, slashes, colons, English etc. become single spaces:
    # "ধুমঘাট - ৯৪৫০" -> "ধুমঘাট", "গ্রাম/রাস্তা: ধূমঘাট" -> "গ্রাম রাস্তা ধূমঘাট"
    return " ".join(NON_LETTERS.sub(" ", text).split())


@dataclass(frozen=True)
class Part:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class ExtractedField:
    """ Represents a field extracted from an address string, including its value and character span."""
    value: str  # cleaned value, used as query and for sliding
    start: int  # character span of the name inside the address (post code etc. excluded)
    end: int
    raw: str = ""  # the address text it came from, e.g. "ডাকঘর: ধুমঘাট - ৯৪৫০"

    def overlaps(self, other: "ExtractedField") -> bool:
        return self.start < other.end and other.start < self.end


def address_parts(address: str) -> list[Part]:
    """The address cut into parts with their spans (see the module docstring); the footer is dropped."""
    footer = FOOTER.search(address)
    limit = footer.start() if footer else len(address)
    cuts = {0, limit}  # part boundaries; separator characters themselves belong to no part
    skip = set()
    for match in SEPARATORS.finditer(address, 0, limit):
        cuts.update((match.start(), match.end()))
        skip.add(match.start())
    for match in CODE_THEN_NAME.finditer(address, 0, limit):
        cuts.add(match.end())
    parts, bounds = [], sorted(cuts)
    for start, end in zip(bounds, bounds[1:]):
        if start in skip:  # the separator itself
            continue
        parts.append(Part(address[start:end], start, end))
    return parts


def _part_at(parts: list[Part], position: int) -> Part | None:
    return next((part for part in parts if part.start <= position < part.end), None)


def _core(text: str, offset: int, raw: str) -> ExtractedField | None:
    # The name inside `text` (which starts at `offset` in the address), or None without Bangla letters
    match = CORE.search(text)
    if not match:
        return None
    return ExtractedField(value=clean_text(match.group()), start=offset + match.start(),
                          end=offset + match.end(), raw=raw)


def extract_field(address: str, label: str, parts: list[Part] | None = None) -> ExtractedField | None:
    # The value after "label:" up to the end of its part, e.g. "ডাকঘর: ধুমঘাট - ৯৪৫০" -> "ধুমঘাট".
    # The label must start a word, so "জেলা" doesn't match inside "উপজেলা". With several labels
    # ("ডাকঘর: বাড়ী, ..., ডাকঘর: বড় মির্জাপুর - ১৬৫২") the one whose part holds a post code wins.
    parts = parts if parts is not None else address_parts(address)
    found = []
    for match in re.finditer(rf"(?<![ঀ-৿]){re.escape(label)}\s*:\s*", address):
        part = _part_at(parts, match.start())
        if part is None:
            continue
        field = _core(address[match.end():part.end], match.end(), part.text.strip())
        if field:
            found.append((bool(find_digit_runs(part.text)), field))
    if not found:
        return None
    return next((field for has_code, field in found if has_code), found[0][1])


def split_segments(address: str, parts: list[Part] | None = None) -> list[ExtractedField]:
    # The address parts with their cleaned names and spans; parts without any Bangla letters (a lone
    # post code, English) are left out
    parts = parts if parts is not None else address_parts(address)
    return [segment for part in parts if (segment := _core(part.text, part.start, part.text.strip()))]


def last_free_segment(segments: list[ExtractedField], used: list[ExtractedField],
                      address: str | None = None) -> ExtractedField | None:
    # The last part not taken by another field, skipping "label: value" parts and local government units:
    # in "..., মোহাম্মাদপুর, ঢাকা উত্তর সিটি করপোরেশন, ঢাকা" the district takes "ঢাকা", then the thana "মোহাম্মাদপুর".
    # With `address` (district only): when the address ends with a city corporation / pourashava and has
    # no district after it ("..., খুলশী, চটগ্রাম সিটি কপোরেশন"), the city's name is the district ("চটগ্রাম").
    # Not for a pourashava, which is named after a town ("সাভার পৌরসভা")
    for index, segment in enumerate(reversed(segments)):
        if any(segment.overlaps(other) for other in used):
            continue
        if ":" in segment.raw:
            continue
        if LOCAL_GOVERNMENT.search(segment.raw):
            if address is not None and index == 0:
                text = address[segment.start:segment.end]
                local = CITY_CORPORATION.search(text)
                city = _core(text[:local.start()], segment.start, segment.raw) if local else None
                if city:
                    return city
            continue
        return segment
    return None


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _looks_like_label(word: str, label: str) -> bool:
    # OCR-damaged labels: "ভাকখর", "তাকবর", "চাকসর", "জাকঘর" for "ডাকঘর"
    return 3 <= len(word) <= len(label) + 2 and _edit_distance(word, label) <= 2


def post_office_before_code(address: str, code: "ExtractedCode", parts: list[Part] | None = None,
                            label: str = "ডাকঘর") -> ExtractedField | None:
    """Without a readable "ডাকঘর:" label, the post office is the name right in front of the post code (NID
    addresses always write "<post office> - <code>"): "মির্জাপুর-১৭০৩" -> "মির্জাপুর",
    "ডাকঘর। গাইবান্ধা ৫৭০০" -> "গাইবান্ধা", "চাকসর- পানপট্টি - ৮৬৪০" -> "পানপট্টি" (garbled label skipped)."""
    parts = parts if parts is not None else address_parts(address)
    part = _part_at(parts, code.start)
    if part is None:
        return None
    before = address[part.start:code.start]
    # Start after the last label-like separator ("কাব: ম কালু- ৮৩২১" -> " ম কালু- ")
    cut = max((m.end() for m in re.finditer(r"[:?=]", before)), default=0)
    text, offset = before[cut:], part.start + cut
    words = list(re.finditer(rf"[{LETTERS}]+", text))
    if len(words) > 1 and _looks_like_label(words[0].group(), label):
        text, offset = text[words[0].end():], offset + words[0].end()
    field = _core(text, offset, part.text.strip())
    if field is None or NOT_POST_CODE.search(field.value):
        return None
    return field


# ---------- post code ----------
# Taken only from the address text, never from the reference data: a post code is 4 Bangla digits
# standing together (e.g. "১২৩০"). English digits are not post codes.

# "পোস্ট কোড: ১২০৭", "পোস্টকোড নং - ১২০৭", "জিপ কোড ১২০৭"
POST_CODE_LABEL = re.compile(r"(?:পো[স্ষ]্?ট\s*কোড|পোঃ?\s*কোড|জিপ\s*কোড)")
# Parts whose number is a house / road / flat / ward etc., never a post code
NOT_POST_CODE = re.compile(r"বাড়ি|বাড়ী|বাসা|হোল্ডিং|হোন্ডিং|রোড|সড়ক|লেন|ব্লক|সেক্টর|ফ্ল্যাট|ফ্লাট|তলা|ওয়ার্ড|ওয়ার্ড|প্লট|নং|নম্বর|মোবাইল|ফোন")


def _house_number(address: str, part: Part, span: tuple[int, int]) -> bool:
    # Is this number a house / road / flat ... number? Only the text right in front of it counts, so a
    # house label earlier in a glued part doesn't block a real code: in
    # "বাসা/হোল্ডিং: .. গ্রাম/রাস্তা: মোল্লাহাট- ৯৩৮০" the code follows "মোল্লাহাট", not "বাসা/হোল্ডিং"
    before = address[part.start:span[0]]
    colons = [m.start() for m in re.finditer(":", before)]
    governing = before[colons[-1] + 1:] if colons else before
    if not re.search(rf"[{LETTERS}]", governing) and colons:
        # The number directly follows a label ("বাড়ি নং: ১২৩৪"): check that label
        governing = before[(colons[-2] + 1) if len(colons) > 1 else 0:colons[-1]]
    return bool(NOT_POST_CODE.search(governing))


def is_bangla_digit(ch: str) -> bool:
    return len(ch) == 1 and ch in BANGLA_DIGITS  # ("" in "০১..." would be True)


@dataclass(frozen=True)
class ExtractedCode:
    value: str  # e.g. "১২০৭", exactly as written
    start: int
    end: int
    how: str  # "label", "post office", "after post office", "standalone", "other"

    @property
    def raw(self) -> str:
        return self.value


def find_digit_runs(text: str, length: int = POST_CODE_LENGTH) -> list[tuple[int, int]]:
    """Slide a window of `length` characters over the text and keep every window made only of Bangla
    digits whose neighbours are not digits: (start, end) spans of the 4-digit groups standing together.
    "ডাকঘর: মোহাম্মদপুর - ১২০৭" -> [(21, 25)]; "১২৩৪৫" (5 digits) and "১২" (2 digits) give nothing."""
    runs = []
    for start in range(len(text) - length + 1):
        window = text[start:start + length]
        if not all(is_bangla_digit(ch) for ch in window):
            continue
        before = text[start - 1] if start > 0 else ""
        after = text[start + length] if start + length < len(text) else ""
        if is_bangla_digit(before) or is_bangla_digit(after):
            continue  # part of a longer number
        runs.append((start, start + length))
    return runs


def extract_post_code(address: str, post_office_label: str = "ডাকঘর",
                      parts: list[Part] | None = None) -> ExtractedCode | None:
    """The post code of the address: a group of exactly 4 Bangla digits found by sliding a 4-character
    window over the text. When several groups exist, the most likely one wins:

    1. after a post code label: "পোস্ট কোড: ১২০৭";
    2. inside a post office part: "ডাকঘর: মোহাম্মদপুর - ১২০৭";
    3. in the part right after it: "ডাকঘর: উতর, ১২৩০";
    4. a part that is only the number: "..., ১২৩০, ...";
    5. any other part, the last one first ("ঢাকা-১২১৫", "কাব: ম কালু- ৮৩২১").
    Groups in house / road / flat / ward ... parts ("বাড়ি নং: ১২৩৪") are never post codes.
    """
    parts = parts if parts is not None else address_parts(address)
    runs = [span for span in find_digit_runs(address) if _part_at(parts, span[0]) is not None]  # not in a footer
    if not runs:
        return None

    def index_of(span: tuple[int, int]) -> int:
        return next(i for i, part in enumerate(parts) if part.start <= span[0] < part.end)

    def code(span: tuple[int, int], how: str) -> ExtractedCode:
        return ExtractedCode(address[span[0]:span[1]], span[0], span[1], how)

    for span in runs:  # 1. labelled
        part = parts[index_of(span)]
        label = POST_CODE_LABEL.search(part.text)
        if label and part.start + label.end() <= span[0]:
            return code(span, "label")

    office = re.compile(rf"(?<![ঀ-৿]){re.escape(post_office_label)}\s*:")
    office_parts = [i for i, part in enumerate(parts) if office.search(part.text)]
    for span in runs:  # 2. inside a post office part
        if index_of(span) in office_parts:
            return code(span, "post office")
    for span in runs:  # 3. right after it
        index = index_of(span)
        if index - 1 in office_parts and not re.search(rf"[{LETTERS}A-Za-z]", parts[index].text):
            return code(span, "after post office")

    usable = [span for span in runs if not _house_number(address, parts[index_of(span)], span)]
    for span in usable:  # 4. a part that is only the number
        if not re.search(rf"[{LETTERS}A-Za-z]", parts[index_of(span)].text):
            return code(span, "standalone")
    if usable:  # 5. any other part, nearest the end of the address
        return code(usable[-1], "other")
    return None
