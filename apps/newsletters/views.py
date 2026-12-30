"""Newsletter views: inbound email handling and mailbox management endpoints."""

import json
from pprint import pprint

from bson.objectid import ObjectId
from django.conf import settings
from django.core.exceptions import RequestDataTooBig
from django.http import Http404, HttpResponse
from django.utils.translation import gettext
from django.views.decorators.http import require_http_methods

from apps.newsletters.encoding import fix_newsletter_encoding
from apps.newsletters.imap import test_mailbox_connection
from apps.newsletters.mailboxes import (
    MNewsletterMailbox,
    MailboxConfigError,
    SECURITY_CHOICES,
    encrypt_password,
    encryption_available,
    feature_enabled,
    global_ca_file,
    mailboxes_for_user,
    mailbox_to_payload,
    max_mailboxes_per_user,
    validate_mailbox_host,
)
from apps.newsletters.models import EmailNewsletter
from apps.reader.models import FeedCredential
from apps.rss_feeds.models import Feed, MStory
from utils import json_functions
from utils import log as logging
from utils.ratelimit import ratelimit
from utils.user_functions import ajax_login_required


def _normalize_improvmx_to_mailgun(improvmx_data):
    """
    Convert ImprovMX JSON format to Mailgun-compatible params.
    apps/newsletters/views.py:11
    """
    params = {}

    # Extract recipient from envelope (the actual NewsBlur newsletter address)
    envelope = improvmx_data.get("envelope", {})
    headers = improvmx_data.get("headers", {})

    # Debug logging to see what we're getting
    # logging.debug(" ---> ImprovMX envelope: %s" % json.dumps(envelope))
    logging.debug(" ---> ImprovMX Delivered-To header: %s" % headers.get("Delivered-To"))
    logging.debug(" ---> ImprovMX X-Forwarded-To header: %s" % headers.get("X-Forwarded-To"))

    if envelope.get("recipient"):
        params["recipient"] = envelope["recipient"]
    elif headers.get("Delivered-To"):
        delivered_to = headers["Delivered-To"]
        params["recipient"] = delivered_to.get("email") if isinstance(delivered_to, dict) else delivered_to

    # Debug: Check what recipient we extracted
    extracted_recipient = params.get("recipient", "")
    logging.debug(" ---> ImprovMX extracted recipient: %s" % extracted_recipient)

    # Check multiple places for samuel
    is_samuel = False
    if "samuel" in str(extracted_recipient).lower():
        is_samuel = True
    elif "samuel" in str(envelope).lower():
        is_samuel = True
    elif "samuel" in str(headers.get("X-Forwarded-To", "")).lower():
        is_samuel = True
    elif "samuel" in str(headers.get("X-Forwarded-For", "")).lower():
        is_samuel = True

    if is_samuel:
        logging.debug(" ---> Email newsletter raw ImprovMX data for samuel: %s" % json.dumps(improvmx_data))

    # Convert 'from' object to "Name <email>" format
    from_data = improvmx_data.get("from", {})
    from_name = from_data.get("name", "")
    from_email = from_data.get("email", "")
    if from_name:
        params["from"] = f"{from_name} <{from_email}>"
    else:
        params["from"] = from_email

    # Map other fields
    params["subject"] = improvmx_data.get("subject", "")
    params["body-html"] = improvmx_data.get("html", "")
    params["body-plain"] = improvmx_data.get("text", "")
    params["timestamp"] = str(improvmx_data.get("timestamp", ""))
    params["headers"] = headers

    # Use message-id as signature (unique identifier)
    params["signature"] = improvmx_data.get("message-id", "")

    return params


def newsletter_receive(request):
    """
    This function is called by email providers' (Mailgun, ImprovMX) receive email webhook.
    This is a private API used for the newsletter app.
    apps/newsletters/views.py:47
    """
    try:
        params = request.POST
    except RequestDataTooBig:
        return HttpResponse("Payload Too Large", status=413)
    provider = "mailgun"

    # If POST is empty, try parsing JSON body (ImprovMX)
    if not params or not len(params.keys()):
        try:
            body = request.body
        except RequestDataTooBig:
            return HttpResponse("Payload Too Large", status=413)
        try:
            body_data = json.loads(body)
            # Check if it looks like ImprovMX format
            # ImprovMX sends: from (dict), envelope, headers, subject, html/text
            if "from" in body_data and isinstance(body_data.get("from"), dict) and "envelope" in body_data:
                params = _normalize_improvmx_to_mailgun(body_data)
                provider = "improvmx"
                logging.debug(" ---> Email newsletter from ImprovMX (normalized)")
            else:
                logging.debug(" ***> Email newsletter unknown format. Body: %s" % body)
                raise Http404
        except (json.JSONDecodeError, ValueError) as e:
            logging.debug(" ***> Email newsletter blank/invalid body: %s, error: %s" % (body, e))
            raise Http404
    else:
        # Convert QueryDict to regular dict for mutability
        # Note: params.dict() returns {key: string}, while dict(params) returns {key: [list]}
        params = params.dict()

    response = HttpResponse("OK")

    if settings.DEBUG or "samuel" in params.get("To", "") or "samuel" in params.get("recipient", ""):
        logging.debug(" ---> Email newsletter (%s): %s" % (provider, params))

    # Final validation
    if not params or not len(params.keys()):
        logging.debug(" ***> Email newsletter blank params after processing")
        raise Http404

    # Fix encoding issues before processing
    params = fix_newsletter_encoding(params)

    email_newsletter = EmailNewsletter()
    story = email_newsletter.receive_newsletter(params)

    if not story:
        raise Http404

    return response


def newsletter_story_after_a_merge(story_hash):
    """The story behind a newsletter permalink whose feed has since been merged into another
    (restore_merged_feed folding a re-added newsletter feed into the restored one, say). The
    hash carries the feed id, DuplicateFeed says which feed took that id's place, and the
    story lives under the survivor's id with the same guid hash. apps/newsletters/views.py"""
    feed_id, _, guid_hash = story_hash.partition(":")
    if not feed_id.isdigit() or not guid_hash:
        return None
    survivor = Feed.get_by_id(int(feed_id))
    if not survivor or survivor.pk == int(feed_id):
        return None
    return MStory.objects(story_hash="%s:%s" % (survivor.pk, guid_hash)).first()


def newsletter_story(request, story_hash):
    try:
        story = MStory.objects.get(story_hash=story_hash)
    except MStory.DoesNotExist:
        # A link mailed before the feed was merged still opens (see apps/rss_feeds/models.py
        # move_one_story for the stored permalink itself).
        story = newsletter_story_after_a_merge(story_hash)
    if not FeedCredential.can_read_story(story, request.user):
        raise Http404

    story = Feed.format_story(story)
    # apps/newsletters/views.py: keep private forwarded newsletter permalinks out of search indexes.
    response = HttpResponse(story["story_content"], content_type="text/html; charset=utf-8")
    response["X-Robots-Tag"] = "noindex, nofollow"
    return response


# ======================
# = User mailbox APIs =
# ======================


class ratelimit_newsletter_mailbox(ratelimit):
    """Per-user cap on connection tests and adds, so the server can't be used to brute-force
    third-party IMAP logins. apps/newsletters/views.py"""

    minutes = 60
    requests = 10

    def key_extra(self, request):
        return "newsletter-mailbox:%s" % request.user.pk


def _require_feature():
    if not feature_enabled():
        raise Http404


def _parse_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_bool(value):
    return str(value).lower() in ("1", "true", "yes", "on")


def _mailbox_form(request, require_password=True):
    """Parse and validate a mailbox form. Returns (fields, password).

    ``password`` is the plaintext entered by the user, or None when blank (on update that keeps
    the existing one). Raises ``MailboxConfigError`` with a user-facing message on bad input.
    """
    host = (request.POST.get("host") or "").strip()
    port = _parse_int(request.POST.get("port"))
    security = (request.POST.get("security") or "ssl").strip()
    username = (request.POST.get("username") or "").strip()
    password = request.POST.get("password") or ""
    folder = (request.POST.get("folder") or "").strip() or "INBOX"
    backfill_days = _parse_int(request.POST.get("backfill_days"), 7)
    mark_seen = _parse_bool(request.POST.get("mark_seen"))
    address = (request.POST.get("address") or "").strip()

    if not host:
        raise MailboxConfigError(gettext("A server address is required."))
    if security not in SECURITY_CHOICES:
        raise MailboxConfigError(gettext("Choose SSL or STARTTLS."))
    if not username:
        raise MailboxConfigError(gettext("A username is required."))
    if require_password and not password:
        raise MailboxConfigError(gettext("A password is required."))
    if backfill_days < 0 or backfill_days > 30:
        raise MailboxConfigError(gettext("Backfill days must be between 0 and 30."))

    validate_mailbox_host(host, port or (993 if security == "ssl" else 143))

    fields = {
        "host": host,
        "port": port or (993 if security == "ssl" else 143),
        "security": security,
        "username": username,
        "folder": folder,
        "mark_seen": mark_seen,
        "backfill_days": backfill_days,
        "address": address,
    }
    return fields, (password or None)


def _poller_dict(fields, password, username):
    return {
        "host": fields["host"],
        "port": fields["port"],
        "ssl": fields["security"] == "ssl",
        "starttls": fields["security"] == "starttls",
        "insecure": False,  # never from the UI
        "ca_file": global_ca_file(),
        "username": fields["username"],
        "password": password,
        "folder": fields["folder"],
        "mark_seen": fields["mark_seen"],
        "backfill_days": fields["backfill_days"],
        "address": fields["address"],
        "user": username,
        "user_mailbox": True,  # re-check the host at connect time
    }


def _get_mailbox(request):
    mailbox_id = request.POST.get("mailbox_id") or ""
    if not mailbox_id or not ObjectId.is_valid(str(mailbox_id)):
        return None
    return MNewsletterMailbox.objects(
        pk=ObjectId(str(mailbox_id)), user_id=request.user.pk, removed__ne=True
    ).first()


@ajax_login_required
@require_http_methods(["GET", "POST"])
@json_functions.json_view
def list_mailboxes(request):
    _require_feature()
    mailboxes = mailboxes_for_user(request.user.pk)
    return {"code": 1, "mailboxes": [mailbox_to_payload(m) for m in mailboxes]}


@ajax_login_required
@require_http_methods(["POST"])
@ratelimit_newsletter_mailbox()
@json_functions.json_view
def add_mailbox(request):
    _require_feature()
    if not encryption_available():
        return {
            "code": -1,
            "message": gettext("Mailbox encryption is not configured on this server."),
        }
    active = MNewsletterMailbox.objects(user_id=request.user.pk, removed__ne=True).count()
    if active >= max_mailboxes_per_user():
        return {"code": -1, "message": gettext("You have reached the maximum number of mailboxes.")}

    try:
        fields, password = _mailbox_form(request, require_password=True)
    except MailboxConfigError as e:
        return {"code": -1, "message": str(e)}

    ok, error = test_mailbox_connection(_poller_dict(fields, password, request.user.username))
    if not ok:
        return {"code": -1, "message": gettext("Could not connect: %(error)s") % {"error": error}}

    mailbox = MNewsletterMailbox(
        user_id=request.user.pk,
        host=fields["host"],
        port=fields["port"],
        security=fields["security"],
        username=fields["username"],
        password_encrypted=encrypt_password(password),
        folder=fields["folder"],
        mark_seen=fields["mark_seen"],
        backfill_days=fields["backfill_days"],
        address=fields["address"],
    )
    mailbox.save()
    logging.user(request, "~FBNewsletters: added IMAP mailbox %s" % fields["host"])
    return {"code": 1, "mailbox": mailbox_to_payload(mailbox)}


@ajax_login_required
@require_http_methods(["POST"])
@ratelimit_newsletter_mailbox()
@json_functions.json_view
def update_mailbox(request):
    _require_feature()
    mailbox = _get_mailbox(request)
    if mailbox is None:
        return {"code": -1, "message": gettext("That mailbox was not found.")}

    try:
        fields, password = _mailbox_form(request, require_password=False)
    except MailboxConfigError as e:
        return {"code": -1, "message": str(e)}

    # The destination (host/port/security/username) is separate from the folder: changing it
    # would hand the stored password to a new server, so it requires the password to be
    # re-entered. apps/newsletters/views.py
    destination_changed = (
        fields["host"] != mailbox.host
        or fields["port"] != mailbox.port
        or fields["security"] != mailbox.security
        or fields["username"] != mailbox.username
    )
    folder_changed = fields["folder"] != mailbox.folder

    password_provided = password is not None
    if destination_changed and not password_provided:
        return {
            "code": -1,
            "message": gettext("Enter your password to change the server."),
        }

    test_password = None
    if password_provided:
        test_password = password
    elif folder_changed:
        # Reuse the stored password to open the new folder on the same server.
        if not encryption_available():
            return {
                "code": -1,
                "message": gettext("Mailbox encryption is not configured on this server."),
            }
        from apps.newsletters.mailboxes import NewsletterCryptoError, decrypt_password

        try:
            test_password = decrypt_password(mailbox.password_encrypted)
        except NewsletterCryptoError:
            return {
                "code": -1,
                "message": gettext("This mailbox's password can't be decrypted. Re-enter it to keep the change."),
            }

    if destination_changed or folder_changed or password_provided:
        ok, error = test_mailbox_connection(_poller_dict(fields, test_password, request.user.username))
        if not ok:
            return {"code": -1, "message": gettext("Could not connect: %(error)s") % {"error": error}}

    mailbox.host = fields["host"]
    mailbox.port = fields["port"]
    mailbox.security = fields["security"]
    mailbox.username = fields["username"]
    mailbox.folder = fields["folder"]
    mailbox.mark_seen = fields["mark_seen"]
    mailbox.backfill_days = fields["backfill_days"]
    mailbox.address = fields["address"]
    if password_provided:
        mailbox.password_encrypted = encrypt_password(password)
    mailbox.save()
    return {"code": 1, "mailbox": mailbox_to_payload(mailbox)}


@ajax_login_required
@require_http_methods(["POST"])
@ratelimit_newsletter_mailbox()
@json_functions.json_view
def test_mailbox(request):
    _require_feature()
    try:
        fields, password = _mailbox_form(request, require_password=True)
    except MailboxConfigError as e:
        return {"code": -1, "message": str(e)}

    ok, error = test_mailbox_connection(_poller_dict(fields, password, request.user.username))
    if ok:
        return {"code": 1, "message": gettext("Connection succeeded.")}
    return {"code": -1, "message": gettext("Could not connect: %(error)s") % {"error": error}}


@ajax_login_required
@require_http_methods(["POST"])
@json_functions.json_view
def pause_mailbox(request):
    _require_feature()
    mailbox = _get_mailbox(request)
    if mailbox is None:
        return {"code": -1, "message": gettext("That mailbox was not found.")}
    mailbox.paused = _parse_bool(request.POST.get("paused")) if "paused" in request.POST else True
    mailbox.save()
    return {"code": 1, "mailbox": mailbox_to_payload(mailbox)}


@ajax_login_required
@require_http_methods(["POST"])
@json_functions.json_view
def remove_mailbox(request):
    _require_feature()
    mailbox = _get_mailbox(request)
    if mailbox is None:
        return {"code": -1, "message": gettext("That mailbox was not found.")}
    # A soft delete that scrubs the credential: keep the imported feeds and stories, drop the
    # username and ciphertext, and stop polling. apps/newsletters/views.py
    mailbox.removed = True
    mailbox.paused = True
    mailbox.username = None
    mailbox.password_encrypted = None
    mailbox.save()
    return {"code": 1}
