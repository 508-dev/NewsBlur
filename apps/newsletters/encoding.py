"""Newsletter encoding repair, shared by the webhook and the IMAP poller."""

from utils import log as logging


def fix_newsletter_encoding(params):
    """
    Fix encoding issues in newsletter email params.

    Sometimes email content is sent as UTF-8 but gets misinterpreted as Windows-1252,
    causing characters like smart quotes and dashes to be corrupted. This function
    detects and fixes those cases.

    Args:
        params: Dictionary containing email fields (subject, body-html, body-plain, etc.)

    Returns:
        Fixed params dictionary
    """
    # Common patterns that indicate UTF-8 was decoded as Windows-1252:
    # â€™ = ' (right single quotation mark, U+2019)
    # â€" = – (en dash, U+2013)
    # â€" = — (em dash, U+2014)
    # â€œ = " (left double quotation mark, U+201C)
    # â€ = " (right double quotation mark, U+201D)
    utf8_as_win1252_patterns = ["â€™", 'â€"', 'â€"', "â€œ", "â€", "â€˜", "â€¦"]

    def needs_fixing(text):
        if not text or not isinstance(text, str):
            return False
        return any(pattern in text for pattern in utf8_as_win1252_patterns)

    def fix_string(s):
        if not s or not isinstance(s, str):
            return s
        if not needs_fixing(s):
            return s
        try:
            # Re-encode as Windows-1252 to get the original bytes, then decode as UTF-8
            return s.encode("windows-1252", errors="ignore").decode("utf-8", errors="replace")
        except (UnicodeDecodeError, UnicodeEncodeError):
            return s

    # Fix all text fields in params
    fields_to_fix = ["subject", "body-html", "body-plain", "body-enriched", "stripped-html", "from"]
    fixed = False
    for field in fields_to_fix:
        if field in params and needs_fixing(params[field]):
            params[field] = fix_string(params[field])
            fixed = True

    if fixed:
        logging.debug(" ---> Fixed encoding in newsletter params")

    return params
