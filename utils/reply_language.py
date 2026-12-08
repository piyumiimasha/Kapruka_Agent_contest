import re


def is_sinhala(text: str) -> bool:
    # Sinhala letters, excluding digits and punctuation.
    return bool(re.search(r"[\u0d85-\u0dc6]", text))


def localized(sinhala: bool, english: str, sinhala_text: str) -> str:
    return sinhala_text if sinhala else english


def reply_style_instruction(sinhala: bool) -> str:
    tone = "\nSound like a helpful friend. Keep it short, warm, and direct. Use everyday words."
    if not sinhala:
        return tone
    return tone + (
        "\nReply to the customer in Sinhala script (සිංහල), including questions and errors. "
        "Use everyday spoken Sri Lankan Sinhala. Say «ඔයා» if you need to address the customer. "
        "Use phrases like «මේ ටික බලන්නකෝ» and «ඔයාට ඕන දවස මොකක්ද?». "
        "Avoid formal phrasing such as «ඔබට», «මෙම», and «සොයාගෙන ඇත». "
        "Keep product names, IDs, prices, order references, and URLs as supplied. "
        "Keep tool names and argument keys unchanged and use English catalog or city keywords "
        "as needed by Kapruka."
    )
