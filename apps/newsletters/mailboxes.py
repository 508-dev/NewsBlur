"""User-managed IMAP mailboxes: the MongoEngine document and credential encryption.

A user-added mailbox lives in ``MNewsletterMailbox``, with its password stored only as a
Fernet ciphertext. The password is write-only from the API's point of view: the document never
returns it, and a blank password on update keeps the stored one.

The Fernet key comes from ``NEWSLETTER_IMAP_ENCRYPTION_KEY``: a single key, or a list of keys
for rotation (the first encrypts, all decrypt, via ``MultiFernet``). When the feature is on but
the key is missing, adding a mailbox is refused and the poller skips DB mailboxes.
apps/newsletters/mailboxes.py
"""

import datetime
import re

import mongoengine as mongo
from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from django.conf import settings

from utils import log as logging
from utils.url_safety import UnsafeUrlError, validate_public_host

DEFAULT_ALLOWED_PORTS = [993, 143]
DEFAULT_MAX_MAILBOXES_PER_USER = 5
DEFAULT_TIMEOUT_SECONDS = 30
SECURITY_CHOICES = ("ssl", "starttls")
BLOCKED_HOST_MESSAGE = "That server address is not allowed."


class NewsletterCryptoError(Exception):
    """The encryption key is missing or a ciphertext cannot be decrypted."""


class MailboxConfigError(Exception):
    """A user-entered mailbox failed validation."""


class MNewsletterMailbox(mongo.Document):
    """A mailbox a reader added for self-hosted newsletter intake."""

    user_id = mongo.IntField(required=True)
    host = mongo.StringField(required=True)
    port = mongo.IntField(default=993)
    # "ssl" (implicit TLS) or "starttls". No cleartext from the UI. insecure and ca_file are
    # settings-only, so they are not stored here.
    security = mongo.StringField(default="ssl")
    username = mongo.StringField()
    password_encrypted = mongo.StringField()
    folder = mongo.StringField(default="INBOX")
    mark_seen = mongo.BooleanField(default=False)
    backfill_days = mongo.IntField(default=7)
    address = mongo.StringField()
    paused = mongo.BooleanField(default=False)
    removed = mongo.BooleanField(default=False)
    # Cursor and status, so the poller can pick up where it left off and the UI can show it.
    uidvalidity = mongo.IntField()
    last_uid = mongo.IntField()
    last_poll_at = mongo.DateTimeField()
    last_success_at = mongo.DateTimeField()
    last_new_count = mongo.IntField()
    last_error = mongo.StringField()
    created_date = mongo.DateTimeField(default=datetime.datetime.now)
    updated_date = mongo.DateTimeField(default=datetime.datetime.now)

    meta = {
        "collection": "newsletter_mailbox",
        "indexes": [("user_id", "removed")],
        "allow_inheritance": False,
        "strict": False,
    }


def feature_enabled():
    return bool(getattr(settings, "NEWSLETTER_IMAP_USER_MAILBOXES", False))


def allowed_ports():
    return [int(port) for port in getattr(settings, "NEWSLETTER_IMAP_ALLOWED_PORTS", DEFAULT_ALLOWED_PORTS)]


def max_mailboxes_per_user():
    return int(getattr(settings, "NEWSLETTER_IMAP_MAX_MAILBOXES_PER_USER", DEFAULT_MAX_MAILBOXES_PER_USER))


def allow_private_hosts():
    return bool(getattr(settings, "NEWSLETTER_IMAP_ALLOW_PRIVATE_HOSTS", False))


def global_ca_file():
    return getattr(settings, "NEWSLETTER_IMAP_CA_FILE", None)


def timeout_seconds():
    return int(getattr(settings, "NEWSLETTER_IMAP_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))


def validate_mailbox_host(host, port):
    """SSRF guard for a user-entered mailbox: port allow-list and public host.

    The message is generic so an attacker cannot learn which hosts are blocked or why.
    apps/newsletters/mailboxes.py
    """
    try:
        port_int = int(port)
    except (TypeError, ValueError):
        raise MailboxConfigError("That port is not allowed.")
    if port_int not in allowed_ports():
        raise MailboxConfigError("That port is not allowed.")
    if allow_private_hosts():
        return
    try:
        validate_public_host(host, port_int)
    except UnsafeUrlError:
        raise MailboxConfigError(BLOCKED_HOST_MESSAGE)


def encryption_keys():
    """The configured Fernet keys, as a list of Fernet instances (first one encrypts).

    A malformed key is treated as unset, so the feature behaves as "not configured" instead of
    raising during ``Fernet(...)``. apps/newsletters/mailboxes.py
    """
    global _bad_key_logged
    raw = getattr(settings, "NEWSLETTER_IMAP_ENCRYPTION_KEY", None)
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        keys = list(raw)
    else:
        keys = [raw]
    result = []
    for key in keys:
        try:
            result.append(Fernet(str(key)))
        except (ValueError, TypeError):
            if not _bad_key_logged:
                _bad_key_logged = True
                logging.error(
                    " ---> NEWSLETTER_IMAP_ENCRYPTION_KEY is not a valid Fernet key; treating it as unset"
                )
    return result


_bad_key_logged = False


def encryption_available():
    return bool(encryption_keys())


def _fernet():
    keys = encryption_keys()
    if not keys:
        return None
    if len(keys) == 1:
        return keys[0]
    return MultiFernet(keys)


def encrypt_password(password):
    fernet = _fernet()
    if fernet is None:
        raise NewsletterCryptoError("NEWSLETTER_IMAP_ENCRYPTION_KEY is not configured")
    return fernet.encrypt(password.encode("utf-8")).decode("utf-8")


def decrypt_password(ciphertext):
    if not ciphertext:
        return ""
    fernet = _fernet()
    if fernet is None:
        raise NewsletterCryptoError("NEWSLETTER_IMAP_ENCRYPTION_KEY is not configured")
    try:
        return fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken as e:
        raise NewsletterCryptoError("Mailbox password cannot be decrypted") from e


# Private and reserved IPv4 ranges, for scrubbing them out of stored errors.
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"169\.254\.\d{1,3}\.\d{1,3}|0\.0\.0\.0)\b"
)


def sanitize_error(message, password=None):
    """Scrub a mailbox error before it is stored or shown: no password, no private addresses."""
    message = str(message or "")
    if password:
        message = message.replace(password, "***")
    message = _PRIVATE_IP_RE.sub("x.x.x.x", message)
    return message[:500]


def _to_poller_dict(mailbox, user, password):
    """A DB mailbox as the poller's normalized dict, with a decrypted password."""
    security = mailbox.security if mailbox.security in SECURITY_CHOICES else "ssl"
    return {
        "host": mailbox.host,
        "port": mailbox.port,
        "ssl": security == "ssl",
        "starttls": security == "starttls",
        "insecure": False,  # never from the UI
        "ca_file": global_ca_file(),
        "username": mailbox.username,
        "password": password,
        "folder": mailbox.folder or "INBOX",
        "mark_seen": mailbox.mark_seen,
        "backfill_days": mailbox.backfill_days,
        "address": mailbox.address or "",
        "user": user.username,
        # The poller reads the cursor from here and writes status back to the document.
        "_mailbox_doc": mailbox,
    }


def poller_dict_for(mailbox, user):
    """Decrypt and normalize a DB mailbox for the poller, or raise NewsletterCryptoError."""
    password = decrypt_password(mailbox.password_encrypted)
    return _to_poller_dict(mailbox, user, password)


def active_mailboxes():
    """Every DB mailbox the poller should poll: not paused, not removed."""
    return list(MNewsletterMailbox.objects(removed__ne=True, paused__ne=True))


def mailboxes_for_user(user_id):
    """A user's mailboxes for the UI, newest first (removed ones are hidden)."""
    return list(MNewsletterMailbox.objects(user_id=user_id, removed__ne=True).order_by("-created_date"))


def mailbox_to_payload(mailbox):
    """The safe JSON payload for one mailbox: config and status, no secrets."""
    return {
        "id": str(mailbox.pk),
        "host": mailbox.host,
        "port": mailbox.port,
        "security": mailbox.security,
        "username": mailbox.username,
        "folder": mailbox.folder,
        "mark_seen": mailbox.mark_seen,
        "backfill_days": mailbox.backfill_days,
        "address": mailbox.address or "",
        "paused": mailbox.paused,
        "last_poll_at": mailbox.last_poll_at.isoformat() if mailbox.last_poll_at else None,
        "last_success_at": mailbox.last_success_at.isoformat() if mailbox.last_success_at else None,
        "last_new_count": mailbox.last_new_count if mailbox.last_new_count is not None else None,
        "last_error": mailbox.last_error or "",
    }


def record_status(mailbox, error=None, new_count=None):
    """Record a poll's outcome on the mailbox document, sanitizing any error."""
    now = datetime.datetime.now()
    mailbox.last_poll_at = now
    if error:
        mailbox.last_error = sanitize_error(error, password=None)
        mailbox.last_new_count = None
    else:
        mailbox.last_success_at = now
        mailbox.last_error = None
        mailbox.last_new_count = new_count if new_count is not None else 0
    mailbox.updated_date = now
    mailbox.save()
