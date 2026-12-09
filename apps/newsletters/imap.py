"""IMAP polling for self-hosted email newsletters.

A self-hosted NewsBlur has no public webhook endpoint, so newsletters can instead be pulled
from an IMAP mailbox. Each mailbox is a dict in ``NEWSLETTER_IMAP_MAILBOXES``::

    NEWSLETTER_IMAP_MAILBOXES = [{
        "host": "imap.example.com",
        "port": 993,                 # optional, default 993
        "ssl": True,                 # optional, default True (implicit TLS)
        "username": "newsletters@example.com",
        "password": "an-app-password",
        "folder": "INBOX",           # optional, default "INBOX"
        "user": "samuel",            # the NewsBlur username the mail belongs to
        "address": "samuel@newsletters.example.com",  # optional, shown in the UI
        "mark_seen": False,          # optional, default False (never mark read)
        "backfill_days": 7,          # optional, default 7 (first-poll lookback)
    }]

Messages are always fetched with ``BODY.PEEK[]``, which never changes flags by itself. The
mailbox is opened read-only (EXAMINE) unless ``mark_seen=True``, which opens it read-write
(SELECT) and stores ``\\Seen`` only after a message is ingested successfully. Nothing is ever
deleted, moved, copied or expunged.

Transport is secure by default: ``ssl=True`` (implicit TLS) or ``starttls=True``. The server
certificate is verified against the system CA store (hostname included); an optional
``ca_file`` points at a private CA bundle. A cleartext connection is refused unless the
mailbox sets ``insecure=True``, which is only for local test servers.

State is a small MongoEngine document keyed by (host, username, folder), holding UIDVALIDITY
and the last processed UID. A UIDVALIDITY change forces a rescan of the backfill window.
Re-polling the same message never creates a second story: the Message-ID becomes the story
signature, which ``EmailNewsletter.receive_newsletter`` already dedups on.

The cursor advances past successfully ingested and permanently skipped messages (oversized, or
a message that fails to ingest). It stops before a message whose fetch fails, so that message
is retried on the next poll rather than silently dropped.
"""

import datetime
import email
import email.policy
import hashlib
import imaplib
import json
import re
import ssl

import mongoengine as mongo
import redis
from django.conf import settings
from django.contrib.auth.models import User
from mongoengine.queryset import NotUniqueError

from apps.newsletters.models import EmailNewsletter, newsletter_email_domain
from apps.newsletters.views import fix_newsletter_encoding
from utils import log as logging

DEFAULT_IMAP_PORT = 993
DEFAULT_IMAP_FOLDER = "INBOX"
DEFAULT_IMAP_BACKFILL_DAYS = 7
DEFAULT_IMAP_MAX_MESSAGE_BYTES = 25 * 1024 * 1024


class MNewsletterIMAPState(mongo.Document):
    """The poll cursor for one mailbox, keyed by a hash of (host, username, folder)."""

    mailbox_key = mongo.StringField(unique=True)
    uidvalidity = mongo.IntField()
    last_uid = mongo.IntField()

    meta = {
        "collection": "newsletter_imap_state",
        "allow_inheritance": False,
        "strict": False,
    }


def imap_mailboxes():
    """The configured IMAP mailboxes (NEWSLETTER_IMAP_MAILBOXES), empty by default."""
    mailboxes = getattr(settings, "NEWSLETTER_IMAP_MAILBOXES", [])
    return [mailbox for mailbox in mailboxes if isinstance(mailbox, dict)]


def imap_address_for_user(user):
    """The configured mailbox ``address`` for a user, or "" when none is configured.

    Used by the web modal to show the mailbox address instead of the forwarding address.
    apps/newsletters/imap.py
    """
    if user is None or not getattr(user, "is_authenticated", False):
        return ""
    for mailbox in imap_mailboxes():
        if mailbox.get("user") == user.username:
            return mailbox.get("address") or ""
    return ""


def mailbox_label(mailbox):
    """A stable, password-free human label for logs: ``user@host``."""
    return "%s@%s" % (mailbox.get("user"), mailbox.get("host"))


def mailbox_key(mailbox):
    """A stable key for the per-mailbox state document and Redis lock."""
    host = mailbox.get("host", "")
    username = mailbox.get("username", "")
    folder = mailbox.get("folder", DEFAULT_IMAP_FOLDER)
    return hashlib.sha1(("%s|%s|%s" % (host, username, folder)).encode("utf-8")).hexdigest()


def _normalize_mailbox(mailbox):
    mailbox = dict(mailbox)
    mailbox.setdefault("port", DEFAULT_IMAP_PORT)
    mailbox.setdefault("ssl", True)
    mailbox.setdefault("starttls", False)
    mailbox.setdefault("insecure", False)
    mailbox.setdefault("folder", DEFAULT_IMAP_FOLDER)
    mailbox.setdefault("mark_seen", False)
    mailbox.setdefault("backfill_days", DEFAULT_IMAP_BACKFILL_DAYS)
    return mailbox


def _quote_folder(folder):
    """Quote a mailbox name as an IMAP quoted string, escaping backslash and double quote.

    imaplib sends ``select``/``status`` arguments raw, so a folder with a space or a reserved
    character would otherwise be mis-parsed by the server. Non-ASCII names (modified UTF-7)
    are not handled; pass the encoded name explicitly if you need one. apps/newsletters/imap.py
    """
    escaped = str(folder).replace("\\", "\\\\").replace('"', '\\"')
    return '"%s"' % escaped


def _max_message_bytes():
    return int(getattr(settings, "NEWSLETTER_IMAP_MAX_MESSAGE_BYTES", DEFAULT_IMAP_MAX_MESSAGE_BYTES))


def poll_newsletter_mailboxes(mailbox_filter=None, dry_run=False):
    """Poll every configured mailbox, or just the one matching ``user@host``.

    A per-mailbox error is logged and the next mailbox still runs. Returns the number of
    mailboxes polled. apps/newsletters/imap.py
    """
    polled = 0
    for raw in imap_mailboxes():
        mailbox = _normalize_mailbox(raw)
        if mailbox_filter and mailbox_filter != mailbox_label(mailbox):
            continue
        polled += 1
        try:
            poll_mailbox(mailbox, dry_run=dry_run)
        except Exception as e:  # noqa: BLE001 - one bad mailbox must not stop the rest
            logging.error(" ---> IMAP poll failed for %s: %s" % (mailbox_label(mailbox), e))
    return polled


def poll_mailbox(mailbox, dry_run=False):
    """Poll one mailbox under a Redis lock, so overlapping polls never double-ingest."""
    key = mailbox_key(mailbox)
    r = redis.Redis(connection_pool=settings.REDIS_STORY_HASH_POOL)
    lock = r.lock("newsletter_imap:%s" % key, timeout=10 * 60, blocking_timeout=0)
    if not lock.acquire(blocking=False):
        logging.debug(" ---> IMAP mailbox %s is already being polled, skipping" % mailbox_label(mailbox))
        return
    try:
        _poll_mailbox(mailbox, dry_run=dry_run)
    finally:
        try:
            lock.release()
        except Exception:  # noqa: BLE001 - a lost lease should not mask the poll result
            pass


def _poll_mailbox(mailbox, dry_run=False):
    user = User.objects.filter(username=mailbox.get("user")).first()
    if user is None:
        logging.error(" ---> IMAP mailbox %s has no NewsBlur user, skipping" % mailbox_label(mailbox))
        return

    try:
        connection = _connect(mailbox)
    except Exception as e:  # noqa: BLE001 - connection/auth errors are logged without the password
        logging.error(" ---> IMAP error connecting to %s: %s" % (mailbox_label(mailbox), e))
        return

    try:
        _poll_connected(connection, mailbox, user, dry_run=dry_run)
    finally:
        try:
            connection.logout()
        except Exception:  # noqa: BLE001 - the server may already be gone
            pass


def _connect(mailbox):
    host = mailbox.get("host")
    port = int(mailbox.get("port", DEFAULT_IMAP_PORT))
    if mailbox.get("ssl", True):
        connection = imaplib.IMAP4_SSL(host, port, ssl_context=_ssl_context(mailbox))
    elif mailbox.get("starttls", False):
        connection = imaplib.IMAP4(host, port)
        connection.starttls(ssl_context=_ssl_context(mailbox))
    elif mailbox.get("insecure", False):
        connection = imaplib.IMAP4(host, port)
    else:
        # A dedicated mailbox may log in with its regular password, so it must never travel
        # in cleartext. apps/newsletters/imap.py
        raise ValueError(
            "IMAP mailbox %s has ssl=False and starttls=False; set ssl or starttls, or set "
            "insecure=True only for a local test server" % mailbox_label(mailbox)
        )
    connection.login(mailbox.get("username"), mailbox.get("password"))
    return connection


def _ssl_context(mailbox):
    """A TLS context that verifies the server certificate and hostname.

    On this container's Python, ``IMAP4_SSL`` and ``starttls`` default to an unverified context
    (no certificate or hostname check), which would let a MITM capture the mailbox password.
    ``ssl.create_default_context()`` requires CERT_REQUIRED and checks the hostname; an optional
    ``ca_file`` points at a private CA bundle for servers whose CA is not in the system store.
    apps/newsletters/imap.py
    """
    ca_file = mailbox.get("ca_file")
    if ca_file:
        return ssl.create_default_context(cafile=ca_file)
    return ssl.create_default_context()


def _poll_connected(connection, mailbox, user, dry_run=False):
    folder = mailbox.get("folder", DEFAULT_IMAP_FOLDER)
    mark_seen = bool(mailbox.get("mark_seen", False))
    # EXAMINE (read-only) unless mark_seen is on, which needs SELECT (read-write) so UID STORE
    # is accepted by the server. dry_run never writes either. apps/newsletters/imap.py
    readonly = (not mark_seen) or dry_run
    typ, _ = connection.select(_quote_folder(folder), readonly=readonly)
    if typ != "OK":
        logging.error(
            " ---> IMAP mailbox %s could not open folder %s" % (mailbox_label(mailbox), folder)
        )
        return

    uidvalidity = _uidvalidity(connection, folder)
    state = _load_state(mailbox_key(mailbox))
    # On the first poll, or after a UIDVALIDITY change, rescan the backfill window instead of
    # trusting a cursor that refers to a different mailbox incarnation.
    last_uid = state.last_uid if state and state.uidvalidity == uidvalidity else None

    uids = _search_uids(connection, mailbox, last_uid)
    if not uids:
        return

    max_bytes = _max_message_bytes()
    new_last_uid = state.last_uid if state else 0
    for uid in uids:
        if last_uid is not None and uid <= last_uid:
            continue

        try:
            size = _fetch_size(connection, uid)
        except Exception as e:  # noqa: BLE001 - a connection error must retry next poll
            logging.error(
                " ---> IMAP mailbox %s: could not read size for uid %s (%s); stopping, will retry"
                % (mailbox_label(mailbox), uid, e)
            )
            break
        if size is not None and size > max_bytes:
            logging.debug(
                " ---> IMAP mailbox %s: skipping oversized message uid %s (%s bytes > %s)"
                % (mailbox_label(mailbox), uid, size, max_bytes)
            )
            new_last_uid = uid
            continue

        try:
            raw = _fetch_raw(connection, uid)
        except Exception as e:  # noqa: BLE001 - a connection error must retry next poll
            logging.error(
                " ---> IMAP mailbox %s: could not fetch uid %s (%s); stopping, will retry"
                % (mailbox_label(mailbox), uid, e)
            )
            break
        if raw is None:
            logging.debug(
                " ---> IMAP mailbox %s: could not fetch uid %s; stopping, will retry"
                % (mailbox_label(mailbox), uid)
            )
            break

        try:
            message = email.message_from_bytes(raw, policy=email.policy.default)
            params = message_to_params(message)
            params["recipient"] = mailbox.get("address") or "%s@%s" % (
                user.username,
                newsletter_email_domain(),
            )
            params = fix_newsletter_encoding(params)

            if dry_run:
                logging.info(
                    " ---> IMAP dry-run %s: %r / %r / %s"
                    % (mailbox_label(mailbox), params.get("from"), params.get("subject"), params.get("signature"))
                )
                continue

            story = EmailNewsletter().receive_newsletter(params, user=user)
            if mark_seen and story is not None:
                # imaplib's uid() does not wrap flags like store() does, so pass the flag list
                # parenthesized. apps/newsletters/imap.py
                typ, data = connection.uid("STORE", str(uid), "+FLAGS", "(\\Seen)")
                if typ != "OK":
                    logging.error(
                        " ---> IMAP mailbox %s: could not mark uid %s seen: %s"
                        % (mailbox_label(mailbox), uid, data)
                    )
        except Exception as e:  # noqa: BLE001 - a poison message is skipped, not retried forever
            logging.error(
                " ---> IMAP mailbox %s: failed to ingest uid %s, skipping: %s"
                % (mailbox_label(mailbox), uid, e)
            )
            new_last_uid = uid
            continue

        new_last_uid = uid

    if not dry_run:
        _save_state(mailbox_key(mailbox), uidvalidity, new_last_uid)


def _uidvalidity(connection, folder):
    # RFC 3501: read UIDVALIDITY from the SELECT/EXAMINE untagged response, not STATUS on the
    # selected mailbox (which it says SHOULD NOT be done). STATUS is only a fallback for
    # servers that don't surface the response code. apps/newsletters/imap.py
    try:
        response = connection.response("UIDVALIDITY")
    except (AttributeError, KeyError, TypeError):
        response = None
    if response is not None:
        # imaplib returns (code, data) with data a list of values, e.g. (b"UIDVALIDITY", [b"1"]).
        values = response[1] if isinstance(response, tuple) and len(response) >= 2 else response
        if values:
            value = values[0] if isinstance(values, (list, tuple)) else values
            uidvalidity = _parse_uidvalidity(value)
            if uidvalidity is not None:
                return uidvalidity

    typ, data = connection.status(_quote_folder(folder), "(UIDVALIDITY)")
    if typ != "OK" or not data:
        return None
    text = " ".join(_decode(item) for item in data)
    match = re.search(r"UIDVALIDITY\s+(\d+)", text)
    if match:
        return int(match.group(1))
    return None


def _parse_uidvalidity(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _search_uids(connection, mailbox, last_uid):
    if last_uid is not None:
        # The explicit "UID" search key is the portable form of a UID range; some servers
        # (greenmail) reject the bare "SEARCH <set>" spelling. apps/newsletters/imap.py
        typ, data = connection.uid("SEARCH", None, "UID", "%d:*" % (last_uid + 1))
    else:
        backfill_days = int(mailbox.get("backfill_days", DEFAULT_IMAP_BACKFILL_DAYS))
        since = (datetime.datetime.now() - datetime.timedelta(days=backfill_days)).strftime("%d-%b-%Y")
        typ, data = connection.uid("SEARCH", None, "SINCE", since)
    if typ != "OK" or not data or not data[0]:
        return []
    try:
        return sorted(int(uid) for uid in _decode(data[0]).split())
    except (TypeError, ValueError):
        return []


def _fetch_size(connection, uid):
    typ, data = connection.uid("FETCH", str(uid), "(RFC822.SIZE)")
    if typ != "OK" or not data:
        return None
    text = _response_text(data)
    match = re.search(r"RFC822\.SIZE\s+(\d+)", text)
    if match:
        return int(match.group(1))
    return None


def _fetch_raw(connection, uid):
    typ, data = connection.uid("FETCH", str(uid), "(BODY.PEEK[])")
    if typ != "OK" or not data:
        return None
    # imaplib returns the message literal as the second element of a (header, bytes) tuple.
    for item in data:
        if isinstance(item, tuple) and len(item) >= 2 and item[1]:
            return item[1]
    return None


def _response_text(data):
    for item in data:
        if isinstance(item, bytes):
            return _decode(item)
        if isinstance(item, tuple) and item:
            return _decode(item[0])
    return ""


def _decode(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def message_to_params(message):
    """Convert a stdlib email Message into Mailgun-shaped params for receive_newsletter.

    The Message-ID becomes the ``signature`` (the dedup key), the Date header the ``timestamp``,
    and every raw header is carried in ``message-headers`` so List-ID / forwarded-newsletter
    extraction see what the webhook path sees. apps/newsletters/imap.py
    """
    params = {
        "from": _header(message, "From"),
        "subject": _header(message, "Subject"),
        "signature": _header(message, "Message-ID"),
        "timestamp": _header(message, "Date"),
    }
    html_body, plain_body = _extract_bodies(message)
    if html_body is not None:
        params["body-html"] = html_body
    if plain_body is not None:
        params["body-plain"] = plain_body
    params["message-headers"] = json.dumps([[name, value] for name, value in message.items()])
    return params


def _header(message, name):
    value = message.get(name)
    # apps/newsletters/imap.py: a header folded onto its own continuation line (a long
    # Message-ID, say) unfolds with leading whitespace; strip it so the story signature and
    # title don't carry it.
    return str(value).strip() if value is not None else ""


def _extract_bodies(message):
    """Return (html, plain) for the first text/html and text/plain parts, either None when absent."""
    html_body = None
    plain_body = None
    candidates = [message] if not message.is_multipart() else [
        part for part in message.walk() if not part.is_multipart()
    ]
    for part in candidates:
        content_type = part.get_content_type()
        payload = _part_payload(part)
        if payload is None:
            continue
        if content_type == "text/html" and html_body is None:
            html_body = payload
        elif content_type == "text/plain" and plain_body is None:
            plain_body = payload
    return html_body, plain_body


def _part_payload(part):
    """The decoded text of a MIME part, handling quoted-printable/base64 and charsets."""
    try:
        payload = part.get_content()
    except (LookupError, UnicodeError, ValueError, AttributeError):
        payload = None
    if payload is None:
        raw = part.get_payload(decode=True)
        if raw is None:
            return None
        charset = part.get_content_charset() or "utf-8"
        try:
            payload = raw.decode(charset, errors="replace")
        except (LookupError, UnicodeError, ValueError):
            payload = raw.decode("utf-8", errors="replace")
    return payload


def _load_state(key):
    try:
        return MNewsletterIMAPState.objects.get(mailbox_key=key)
    except MNewsletterIMAPState.DoesNotExist:
        return None


def _save_state(key, uidvalidity, last_uid):
    try:
        state = MNewsletterIMAPState.objects.get(mailbox_key=key)
    except MNewsletterIMAPState.DoesNotExist:
        try:
            MNewsletterIMAPState.objects.create(mailbox_key=key, uidvalidity=uidvalidity, last_uid=last_uid)
        except NotUniqueError:
            state = MNewsletterIMAPState.objects.get(mailbox_key=key)
            state.uidvalidity = uidvalidity
            state.last_uid = last_uid
            state.save()
    else:
        state.uidvalidity = uidvalidity
        state.last_uid = last_uid
        state.save()
