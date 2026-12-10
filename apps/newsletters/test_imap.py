"""Tests for IMAP polling of self-hosted email newsletters."""

import email
import email.policy
import imaplib
import json
import ssl
from email.message import EmailMessage
from unittest.mock import MagicMock, patch

from django.test import TestCase, override_settings

from apps.newsletters.imap import (
    MNewsletterIMAPState,
    _quote_folder,
    message_to_params,
    poll_mailbox,
    poll_newsletter_mailboxes,
)
from apps.newsletters.models import EmailNewsletter, newsletter_email_domain, newsletter_email_domains
from apps.newsletters.tests import NewsletterFixture
from apps.rss_feeds.models import MStory


def build_raw(subject="A newsletter", sender="Sender <sender@example.com>", message_id=None, html=None,
              plain=None, date="Mon, 1 Dec 2026 10:00:00 +0000", list_id=None):
    """A synthetic RFC 822 newsletter message, built with the stdlib email package."""
    msg = EmailMessage()
    msg["From"] = sender
    msg["Subject"] = subject
    if message_id:
        msg["Message-ID"] = message_id
    msg["Date"] = date
    if list_id:
        msg["List-ID"] = list_id
    if html is not None and plain is not None:
        msg.set_content(plain)
        msg.add_alternative(html, subtype="html")
    elif html is not None:
        msg.set_content(html, subtype="html")
    elif plain is not None:
        msg.set_content(plain)
    return msg.as_bytes()


def raw_quoted_printable():
    return (
        b"From: Sender <sender@example.com>\r\n"
        b"Subject: =?utf-8?Q?Caf=C3=A9?=\r\n"
        b"Message-ID: <qp@example.com>\r\n"
        b"Date: Mon, 1 Dec 2026 10:00:00 +0000\r\n"
        b"Content-Type: text/plain; charset=utf-8\r\n"
        b"Content-Transfer-Encoding: quoted-printable\r\n"
        b"\r\n"
        b"Caf=C3=A9 costs =E2=82=AC5"
    )


def raw_latin1():
    return (
        b"From: Sender <sender@example.com>\r\n"
        b"Subject: =?iso-8859-1?Q?Caf=E9?=\r\n"
        b"Message-ID: <latin1@example.com>\r\n"
        b"Date: Mon, 1 Dec 2026 10:00:00 +0000\r\n"
        b"Content-Type: text/plain; charset=iso-8859-1\r\n"
        b"Content-Transfer-Encoding: 8bit\r\n"
        b"\r\n"
        b"Caf\xe9"
    )


def raw_gmail_forward(message_id=None):
    body = (
        "---------- Forwarded message ---------\n"
        "From: Original Sender <orig@newsletters.example.com>\n"
        "Date: Mon, 1 Dec 2026 10:00:00 +0000\n"
        "Subject: The Original Newsletter\n"
        "To: me@example.com\n"
        "\n"
        "Original newsletter body"
    )
    msg = EmailMessage()
    msg["From"] = "Me <me@example.com>"
    msg["Subject"] = "Fwd: The Original Newsletter"
    if message_id:
        msg["Message-ID"] = message_id
    msg["Date"] = "Mon, 1 Dec 2026 11:00:00 +0000"
    msg.set_content(body)
    return msg.as_bytes()


class FakeIMAP:
    """A stand-in for an imaplib connection, driven by a dict of uid -> raw message bytes."""

    def __init__(self, messages, uidvalidity=12345):
        self.messages = dict(messages)
        self.uidvalidity = uidvalidity
        self.stored_seen = []
        self.searches = []
        self.selected = []
        self.status_calls = []
        self.login_args = []
        self.logged_out = False
        self.raise_on_login = None
        self.starttls_called = False
        self.readonly = None
        # Whether response("UIDVALIDITY") surfaces the value, as a real server's SELECT/EXAMINE
        # untagged response does. False forces the STATUS fallback path.
        self.respond_uidvalidity = True
        # When True, STORE on a read-only (EXAMINE) mailbox returns NO, like a real server.
        self.reject_store_readonly = True
        # When True, STORE always returns NO, to exercise the failure logging path.
        self.store_returns_no = False
        # UIDs whose FETCH (RFC822.SIZE or BODY.PEEK[]) raises, simulating a connection error.
        self.fail_fetch_uids = set()

    def login(self, username, password):
        self.login_args.append((username, password))
        if self.raise_on_login is not None:
            raise self.raise_on_login

    def starttls(self, ssl_context=None):
        self.starttls_called = True
        self.starttls_ssl_context = ssl_context
        return ("OK", [])

    def response(self, code):
        if code.upper() == "UIDVALIDITY" and self.respond_uidvalidity:
            return [str(self.uidvalidity).encode()]
        return [None]

    def select(self, folder, readonly=False):
        self.selected.append((folder, readonly))
        self.readonly = readonly
        return ("OK", [b"1"])

    def status(self, folder, *args):
        self.status_calls.append(folder)
        return ("OK", [('"%s" (UIDVALIDITY %d)' % (folder, self.uidvalidity)).encode()])

    def uid(self, command, *args):
        if command == "SEARCH":
            self.searches.append(args)
            return self._search(*args)
        if command == "FETCH":
            return self._fetch(*args)
        if command == "STORE":
            if (self.reject_store_readonly and self.readonly) or self.store_returns_no:
                return ("NO", [b"STORE not allowed"])
            self.stored_seen.append(args[0])
            return ("OK", [b""])
        return ("OK", [b""])

    def _search(self, *args):
        criteria = args[1:]
        uids = sorted(self.messages.keys())
        # A trailing "<start>:*" criterion (optionally after the "UID" keyword) is a UID range.
        for criterion in criteria:
            text = str(criterion)
            if text.endswith(":*"):
                start = int(text.rstrip(":*"))
                uids = [u for u in uids if u >= start]
        return ("OK", [b" ".join(str(u).encode() for u in uids)])

    def _fetch(self, *args):
        uid = int(args[0])
        what = args[1]
        if uid in self.fail_fetch_uids:
            raise imaplib.IMAP4.error("simulated fetch failure")
        raw = self.messages[uid]
        if what == "(RFC822.SIZE)":
            return ("OK", [b"%d (UID %d RFC822.SIZE %d)" % (uid, uid, len(raw))])
        if what == "(BODY.PEEK[])":
            return ("OK", [(b"%d (UID %d BODY[] {%d}" % (uid, uid, len(raw)), raw), b")"])
        return ("OK", [b""])

    def logout(self):
        self.logged_out = True


class IMAPFixture(NewsletterFixture):
    def setUp(self):
        super().setUp()
        MNewsletterIMAPState.objects.delete()
        self.imap_redis_patcher = patch("apps.newsletters.imap.redis.Redis")
        self.mock_imap_redis = self.imap_redis_patcher.start()
        self.addCleanup(self.imap_redis_patcher.stop)
        self.lock = MagicMock()
        self.lock.acquire.return_value = True
        self.mock_imap_redis.return_value.lock.return_value = self.lock

    def make_mailbox(self, **overrides):
        mailbox = {
            "host": "imap.example.com",
            "username": "newsletters@example.com",
            "password": "super-secret-password",
            "user": "newsletteruser",
            "address": "newsletters@example.com",
        }
        mailbox.update(overrides)
        return mailbox

    def poll(self, mailbox=None, **kwargs):
        return poll_mailbox(mailbox or self.make_mailbox(), **kwargs)

    def story_count(self):
        return MStory.objects(story_guid__startswith=self.guid_prefix).count()


class Test_MessageToParams(TestCase):
    def test_multipart_alternative(self):
        raw = build_raw(html="<p>Hello</p>", plain="Hello", message_id="<mp@example.com>")
        params = message_to_params(email.message_from_bytes(raw, policy=email.policy.default))

        self.assertEqual(params["from"], "Sender <sender@example.com>")
        self.assertEqual(params["subject"], "A newsletter")
        self.assertEqual(params["signature"], "<mp@example.com>")
        self.assertIn("Hello", params["body-html"])
        self.assertIn("Hello", params["body-plain"])
        self.assertIn(["From", "Sender <sender@example.com>"], json.loads(params["message-headers"]))

    def test_quoted_printable(self):
        params = message_to_params(
            email.message_from_bytes(raw_quoted_printable(), policy=email.policy.default)
        )

        self.assertEqual(params["subject"], "Café")
        self.assertEqual(params["body-plain"].strip(), "Café costs €5")

    def test_non_utf8_charset(self):
        params = message_to_params(
            email.message_from_bytes(raw_latin1(), policy=email.policy.default)
        )

        self.assertEqual(params["subject"], "Café")
        self.assertEqual(params["body-plain"].strip(), "Café")

    def test_html_only(self):
        raw = build_raw(html="<p>only html</p>", message_id="<html-only@example.com>")
        params = message_to_params(email.message_from_bytes(raw, policy=email.policy.default))

        self.assertIn("only html", params["body-html"])
        self.assertNotIn("body-plain", params)

    def test_missing_message_id(self):
        raw = build_raw(plain="no id")
        params = message_to_params(email.message_from_bytes(raw, policy=email.policy.default))

        self.assertEqual(params["signature"], "")

    def test_gmail_forward_keeps_the_forwarded_block(self):
        params = message_to_params(
            email.message_from_bytes(raw_gmail_forward("<gmail-fwd@example.com>"), policy=email.policy.default)
        )

        self.assertIn("Forwarded message", params["body-plain"])
        self.assertIn("orig@newsletters.example.com", params["body-plain"])


class Test_IMAPPolling(IMAPFixture, TestCase):
    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_read_only_by_default(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-ro@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        self.poll()

        self.assertEqual(fake.selected, [('"INBOX"', True)])
        self.assertEqual(fake.stored_seen, [])
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_mark_seen_only_after_success(self, mock_ssl):
        good = build_raw(subject="Good", message_id="%s-good@example.com" % self.guid_prefix)
        bad = build_raw(subject="Bad", message_id="%s-bad@example.com" % self.guid_prefix)
        fake = FakeIMAP({1: bad, 2: good})
        mock_ssl.return_value = fake

        real_receive = EmailNewsletter.receive_newsletter

        def flaky_receive(self_instance, params, user=None):
            if params.get("subject") == "Bad":
                raise RuntimeError("simulated ingestion failure")
            return real_receive(self_instance, params, user=user)

        with patch.object(EmailNewsletter, "receive_newsletter", flaky_receive):
            self.poll(self.make_mailbox(mark_seen=True))

        # mark_seen opens the mailbox read-write (SELECT), so STORE is accepted.
        self.assertEqual(fake.selected, [('"INBOX"', False)])
        # Only the successfully ingested message is marked seen.
        self.assertEqual(fake.stored_seen, ["2"])
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_uid_state_advances(self, mock_ssl):
        fake = FakeIMAP({
            1: build_raw(message_id="%s-1@example.com" % self.guid_prefix),
            2: build_raw(message_id="%s-2@example.com" % self.guid_prefix),
        })
        mock_ssl.return_value = fake

        self.poll()
        state = MNewsletterIMAPState.objects.get()
        self.assertEqual((state.uidvalidity, state.last_uid), (12345, 2))
        self.assertEqual(self.story_count(), 2)

        fake = FakeIMAP({
            1: build_raw(message_id="%s-1@example.com" % self.guid_prefix),
            2: build_raw(message_id="%s-2@example.com" % self.guid_prefix),
            3: build_raw(message_id="%s-3@example.com" % self.guid_prefix),
        })
        mock_ssl.return_value = fake
        self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.last_uid, 3)
        self.assertEqual(self.story_count(), 3)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_uidvalidity_reset_rescans_and_dedups(self, mock_ssl):
        raw = build_raw(message_id="%s-reset@example.com" % self.guid_prefix)
        fake = FakeIMAP({1: raw})
        mock_ssl.return_value = fake
        self.poll()
        self.assertEqual(self.story_count(), 1)

        # The mailbox was recreated: new UIDVALIDITY, new UID, same Message-ID.
        fake = FakeIMAP({100: raw}, uidvalidity=99999)
        mock_ssl.return_value = fake
        self.poll()

        # A rescan used the backfill (SINCE) search, not the stale UID cursor.
        self.assertTrue(any("SINCE" in [str(c) for c in search] for search in fake.searches))
        state = MNewsletterIMAPState.objects.get()
        self.assertEqual((state.uidvalidity, state.last_uid), (99999, 100))
        # The Message-ID dedups: no second story for the same newsletter.
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_size_skip(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-big@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        with override_settings(NEWSLETTER_IMAP_MAX_MESSAGE_BYTES=10):
            self.poll()

        self.assertEqual(self.story_count(), 0)

    @patch("apps.newsletters.imap.logging.error")
    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_auth_failure_does_not_log_password(self, mock_ssl, mock_error):
        fake = FakeIMAP({})
        fake.raise_on_login = imaplib.IMAP4.error("authentication failed")
        mock_ssl.return_value = fake

        self.poll()

        self.assertTrue(mock_error.called)
        for call in mock_error.call_args_list:
            self.assertNotIn("super-secret-password", str(call))

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_unknown_user(self, mock_ssl):
        self.poll(self.make_mailbox(user="nobody"))

        mock_ssl.assert_not_called()
        self.assertEqual(self.story_count(), 0)

    @override_settings(NEWSLETTER_IMAP_MAILBOXES=[])
    def test_noop_with_no_settings(self):
        self.assertEqual(poll_newsletter_mailboxes(), 0)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_gmail_forwarded_newsletter_uses_the_original_sender(self, mock_ssl):
        fake = FakeIMAP({1: raw_gmail_forward("%s-fwd@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        self.poll()

        story = MStory.objects.get(story_guid="%s-fwd@example.com" % self.guid_prefix)
        self.assertEqual(story.story_title, "The Original Newsletter")
        self.assertEqual(story.story_author_name, "Original Sender <orig@newsletters.example.com>")
        self.assertEqual(story.newsletter_identity, "orig@newsletters.example.com")

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_list_id_header_is_preserved(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(
            message_id="%s-listid@example.com" % self.guid_prefix,
            list_id="Hipersonica <hipersonica.substack.com>",
        )})
        mock_ssl.return_value = fake

        self.poll()

        story = MStory.objects.get(story_guid="%s-listid@example.com" % self.guid_prefix)
        self.assertEqual(story.newsletter_identity, "list-id:hipersonica.substack.com")
        self.assertEqual(story.newsletter_identity_source, "list-id")

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_store_failure_is_logged(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-storefail@example.com" % self.guid_prefix)})
        fake.store_returns_no = True
        mock_ssl.return_value = fake

        with patch("apps.newsletters.imap.logging.error") as mock_error:
            self.poll(self.make_mailbox(mark_seen=True))

        self.assertEqual(self.story_count(), 1)
        self.assertTrue(any("mark uid 1 seen" in str(c) for c in mock_error.call_args_list))

    def test_quote_folder_escapes_special_chars(self):
        self.assertEqual(_quote_folder("INBOX"), '"INBOX"')
        self.assertEqual(_quote_folder("My Folder"), '"My Folder"')
        self.assertEqual(_quote_folder('say "hi"'), '"say \\"hi\\""')
        self.assertEqual(_quote_folder("a\\b"), '"a\\\\b"')

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_folder_name_is_quoted_on_select(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-folder@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        self.poll(self.make_mailbox(folder="[Gmail]/All Mail"))

        self.assertEqual(fake.selected[0][0], '"[Gmail]/All Mail"')
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4")
    def test_starttls_used_when_configured(self, mock_imap4):
        fake = FakeIMAP({1: build_raw(message_id="%s-starttls@example.com" % self.guid_prefix)})
        mock_imap4.return_value = fake

        self.poll(self.make_mailbox(ssl=False, starttls=True))

        self.assertTrue(fake.starttls_called)
        self.assertEqual(fake.login_args, [("newsletters@example.com", "super-secret-password")])
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_ssl_uses_a_verifying_context(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-sslctx@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        self.poll()

        context = mock_ssl.call_args.kwargs["ssl_context"]
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    @patch("apps.newsletters.imap.imaplib.IMAP4")
    def test_starttls_uses_a_verifying_context(self, mock_imap4):
        fake = FakeIMAP({1: build_raw(message_id="%s-starttlsctx@example.com" % self.guid_prefix)})
        mock_imap4.return_value = fake

        self.poll(self.make_mailbox(ssl=False, starttls=True))

        context = fake.starttls_ssl_context
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    @patch("apps.newsletters.imap.ssl.create_default_context")
    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_ca_file_is_honoured(self, mock_ssl, mock_create_default_context):
        fake = FakeIMAP({1: build_raw(message_id="%s-cafile@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake
        mock_create_default_context.return_value = MagicMock()

        self.poll(self.make_mailbox(ca_file="/etc/ssl/private-ca.pem"))

        mock_create_default_context.assert_called_once_with(cafile="/etc/ssl/private-ca.pem")

    @patch("apps.newsletters.imap.imaplib.IMAP4")
    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_cleartext_refused_without_insecure(self, mock_ssl, mock_imap4):
        with patch("apps.newsletters.imap.logging.error") as mock_error:
            self.poll(self.make_mailbox(ssl=False))

        self.assertFalse(mock_imap4.called)
        self.assertFalse(mock_ssl.called)
        self.assertTrue(any("insecure=True" in str(c) for c in mock_error.call_args_list))
        self.assertEqual(self.story_count(), 0)

    @patch("apps.newsletters.imap.imaplib.IMAP4")
    def test_insecure_allows_cleartext(self, mock_imap4):
        fake = FakeIMAP({1: build_raw(message_id="%s-insecure@example.com" % self.guid_prefix)})
        mock_imap4.return_value = fake

        self.poll(self.make_mailbox(ssl=False, insecure=True))

        self.assertEqual(fake.login_args, [("newsletters@example.com", "super-secret-password")])
        self.assertEqual(self.story_count(), 1)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_fetch_failure_stops_cursor(self, mock_ssl):
        fake = FakeIMAP({
            1: build_raw(message_id="%s-ff-1@example.com" % self.guid_prefix),
            2: build_raw(message_id="%s-ff-2@example.com" % self.guid_prefix),
            3: build_raw(message_id="%s-ff-3@example.com" % self.guid_prefix),
        })
        fake.fail_fetch_uids = {2}
        mock_ssl.return_value = fake

        self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.last_uid, 1)
        self.assertEqual(self.story_count(), 1)

        # Once the fetch succeeds, uid 2 and 3 are picked up on the next poll.
        fake = FakeIMAP({
            1: build_raw(message_id="%s-ff-1@example.com" % self.guid_prefix),
            2: build_raw(message_id="%s-ff-2@example.com" % self.guid_prefix),
            3: build_raw(message_id="%s-ff-3@example.com" % self.guid_prefix),
        })
        mock_ssl.return_value = fake
        self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.last_uid, 3)
        self.assertEqual(self.story_count(), 3)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_poison_message_advances_cursor(self, mock_ssl):
        fake = FakeIMAP({
            1: build_raw(subject="Good1", message_id="%s-p-1@example.com" % self.guid_prefix),
            2: build_raw(subject="Poison", message_id="%s-p-2@example.com" % self.guid_prefix),
            3: build_raw(subject="Good3", message_id="%s-p-3@example.com" % self.guid_prefix),
        })
        mock_ssl.return_value = fake

        real_receive = EmailNewsletter.receive_newsletter

        def flaky_receive(self_instance, params, user=None):
            if params.get("subject") == "Poison":
                raise RuntimeError("poison")
            return real_receive(self_instance, params, user=user)

        with patch.object(EmailNewsletter, "receive_newsletter", flaky_receive):
            self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.last_uid, 3)
        self.assertEqual(self.story_count(), 2)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_uidvalidity_read_from_response_not_status(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-uv-1@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.uidvalidity, 12345)
        self.assertEqual(fake.status_calls, [])

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_uidvalidity_falls_back_to_status(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-uvfb-1@example.com" % self.guid_prefix)})
        fake.respond_uidvalidity = False
        mock_ssl.return_value = fake

        self.poll()

        state = MNewsletterIMAPState.objects.get()
        self.assertEqual(state.uidvalidity, 12345)
        self.assertNotEqual(fake.status_calls, [])


class Test_DefaultPath(NewsletterFixture, TestCase):
    def test_default_domains_are_today_s_two(self):
        self.assertEqual(
            newsletter_email_domains(),
            ["newsletters.newsblur.com", "improvmx.newsblur.com"],
        )
        self.assertEqual(newsletter_email_domain(), "newsletters.newsblur.com")

    def test_user_from_email_accepts_the_default_domains(self):
        for address in [
            "newsletteruser-abc123@newsletters.newsblur.com",
            "newsletteruser+abc123@newsletters.newsblur.com",
            "newsletteruser.abc123@newsletters.newsblur.com",
            "newsletteruser-abc123@improvmx.newsblur.com",
        ]:
            self.assertEqual(EmailNewsletter()._user_from_email(address), self.user)

        self.assertIsNone(EmailNewsletter()._user_from_email("newsletteruser-abc123@evil.example.com"))
        self.assertIsNone(EmailNewsletter()._user_from_email(""))

    @override_settings(NEWSLETTER_EMAIL_DOMAINS=["newsletters.example.org", "improvmx.example.org"])
    def test_user_from_email_accepts_a_configured_domain(self):
        self.assertEqual(
            EmailNewsletter()._user_from_email("newsletteruser-abc123@newsletters.example.org"), self.user
        )
        self.assertEqual(newsletter_email_domain(), "newsletters.example.org")
        # A default domain is no longer accepted once the list is overridden.
        self.assertIsNone(
            EmailNewsletter()._user_from_email("newsletteruser-abc123@newsletters.newsblur.com")
        )
