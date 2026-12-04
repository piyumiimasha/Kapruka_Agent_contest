import re


def is_sinhala(text: str) -> bool:
    # Sinhala letters, excluding digits and punctuation.
    return bool(re.search(r"[\u0d85-\u0dc6]", text))


def localized(sinhala: bool, english: str, sinhala_text: str) -> str:
    return sinhala_text if sinhala else english


def sinhala_reply_instruction(sinhala: bool) -> str:
    if not sinhala:
        return ""
    return (
        "\nReply to the customer in Sinhala script (සිංහල), including questions and errors. "
        "Keep product names, IDs, prices, order references, and URLs as supplied. "
        "Keep tool names and argument keys unchanged and use English catalog or city keywords "
        "as needed by Kapruka."
    )
