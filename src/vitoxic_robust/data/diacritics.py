import unicodedata


def strip_diacritics(text: str) -> str:
    out = []
    for ch in text:
        if ch == "đ":
            out.append("d")
        elif ch == "Đ":
            out.append("D")
        else:
            base = unicodedata.normalize("NFD", ch)[0]
            out.append(base if len(unicodedata.normalize("NFC", base)) == 1 else ch)
    stripped = "".join(out)
    if len(stripped) != len(text):
        raise ValueError("diacritic stripping must keep the text length")
    return stripped
