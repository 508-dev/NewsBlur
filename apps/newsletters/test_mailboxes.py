"""Tests for user-managed IMAP mailboxes."""

import json
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet
from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from django.urls import reverse

from apps.newsletters.mailboxes import (
    MNewsletterMailbox,
    decrypt_password,
    encrypt_password,
    sanitize_error,
    validate_mailbox_host,
)
from apps.newsletters.tests import NewsletterFixture
from apps.newsletters.test_imap import FakeIMAP, build_raw
from apps.newsletters.views import (
    add_mailbox,
    ratelimit_newsletter_mailbox,
    test_mailbox,
    update_mailbox,
)
from apps.rss_feeds.models import MStory

TEST_KEY = Fernet.generate_key().decode()
TEST_KEY_2 = Fernet.generate_key().decode()


def form_data(**overrides):
    data = {
        "host": "imap.example.com",
        "port": "993",
        "security": "ssl",
        "username": "u@example.com",
        "password": "secret",
        "folder": "INBOX",
        "mark_seen": "0",
        "backfill_days": "7",
    }
    data.update(overrides)
    return data


class MailboxFixture(NewsletterFixture):
    def setUp(self):
        super().setUp()
        MNewsletterMailbox.objects.delete()
        self.imap_redis_patcher = patch("apps.newsletters.imap.redis.Redis")
        self.mock_imap_redis = self.imap_redis_patcher.start()
        self.addCleanup(self.imap_redis_patcher.stop)
        self.lock = MagicMock()
        self.lock.acquire.return_value = True
        self.mock_imap_redis.return_value.lock.return_value = self.lock
        self.other_user = User.objects.create_user(username="otheruser", email="")
        self.client.force_login(self.user)

    def post(self, name, data=None):
        return self.client.post(reverse(name), data=data or {})

    def make_mailbox_doc(self, **overrides):
        fields = {
            "user_id": self.user.pk,
            "host": "imap.example.com",
            "port": 993,
            "security": "ssl",
            "username": "u@example.com",
            "password_encrypted": encrypt_password("secret"),
            "folder": "INBOX",
            "mark_seen": False,
            "backfill_days": 7,
        }
        fields.update(overrides)
        doc = MNewsletterMailbox(**fields)
        doc.save()
        return doc


@override_settings(NEWSLETTER_IMAP_USER_MAILBOXES=True, NEWSLETTER_IMAP_ENCRYPTION_KEY=TEST_KEY)
class Test_Credentials(MailboxFixture, TestCase):
    def test_encryption_round_trip(self):
        ciphertext = encrypt_password("hunter2")
        self.assertNotIn("hunter2", ciphertext)
        self.assertEqual(decrypt_password(ciphertext), "hunter2")

    def test_no_plaintext_password_field(self):
        self.assertNotIn("password", MNewsletterMailbox._fields)

    def test_key_rotation(self):
        ciphertext = encrypt_password("hunter2")
        with override_settings(NEWSLETTER_IMAP_ENCRYPTION_KEY=[TEST_KEY_2, TEST_KEY]):
            self.assertEqual(decrypt_password(ciphertext), "hunter2")
            new_ciphertext = encrypt_password("hunter3")
            self.assertEqual(decrypt_password(new_ciphertext), "hunter3")

    @override_settings(NEWSLETTER_IMAP_USER_MAILBOXES=False)
    def test_feature_off_returns_404(self):
        response = self.client.get(reverse("newsletter-mailboxes"))
        self.assertEqual(response.status_code, 404)

    @override_settings(NEWSLETTER_IMAP_ENCRYPTION_KEY=None)
    @patch("apps.newsletters.mailboxes.validate_public_host")
    def test_missing_key_refuses_add(self, mock_validate):
        mock_validate.return_value = set()
        response = self.post("newsletter-mailboxes-add", form_data())
        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        self.assertIn("encryption", data["message"].lower())
        self.assertEqual(MNewsletterMailbox.objects.count(), 0)

    @override_settings(NEWSLETTER_IMAP_ENCRYPTION_KEY="not-a-valid-fernet-key")
    def test_malformed_key_is_treated_as_unconfigured(self):
        from apps.newsletters.mailboxes import encryption_available, encryption_keys

        self.assertEqual(encryption_keys(), [])
        self.assertFalse(encryption_available())

        response = self.post("newsletter-mailboxes-add", form_data())
        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        self.assertIn("encryption", data["message"].lower())
        self.assertEqual(MNewsletterMailbox.objects.count(), 0)


class Test_Validation(MailboxFixture, TestCase):
    def test_port_allow_list(self):
        with self.assertRaises(Exception):
            validate_mailbox_host("imap.example.com", 80)

    def test_private_host_is_blocked(self):
        from apps.newsletters.mailboxes import MailboxConfigError

        with self.assertRaises(MailboxConfigError):
            validate_mailbox_host("127.0.0.1", 993)

    def test_security_choices_allow_only_ssl_and_starttls(self):
        with override_settings(NEWSLETTER_IMAP_USER_MAILBOXES=True, NEWSLETTER_IMAP_ENCRYPTION_KEY=TEST_KEY):
            response = self.post("newsletter-mailboxes-test", form_data(security="cleartext"))
            data = json.loads(response.content)
            self.assertEqual(data["code"], -1)

    def test_sanitize_error_scrubs_password_and_private_ips(self):
        self.assertEqual(sanitize_error("login failed for secret", password="secret"), "login failed for ***")
        self.assertEqual(sanitize_error("connect to 10.0.0.1 failed"), "connect to x.x.x.x failed")


@override_settings(NEWSLETTER_IMAP_USER_MAILBOXES=True, NEWSLETTER_IMAP_ENCRYPTION_KEY=TEST_KEY)
class Test_Endpoints(MailboxFixture, TestCase):
    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_add_tests_connection_and_saves_on_success(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        mock_test.return_value = (True, None)

        response = self.post("newsletter-mailboxes-add", form_data())

        data = json.loads(response.content)
        self.assertEqual(data["code"], 1)
        doc = MNewsletterMailbox.objects.get(user_id=self.user.pk)
        self.assertEqual(doc.host, "imap.example.com")
        self.assertNotEqual(doc.password_encrypted, "secret")
        mock_test.assert_called_once()

    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_add_does_not_save_when_connection_fails(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        mock_test.return_value = (False, "connection refused")

        response = self.post("newsletter-mailboxes-add", form_data())

        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        self.assertEqual(MNewsletterMailbox.objects.count(), 0)

    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_update_keeps_password_when_blank(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        mock_test.return_value = (True, None)
        doc = self.make_mailbox_doc()
        original_ciphertext = doc.password_encrypted

        response = self.post(
            "newsletter-mailboxes-update",
            form_data(password="", mailbox_id=str(doc.pk), folder="Archive"),
        )

        data = json.loads(response.content)
        self.assertEqual(data["code"], 1)
        doc.reload()
        self.assertEqual(doc.folder, "Archive")
        self.assertEqual(doc.password_encrypted, original_ciphertext)

    def test_remove_scrubs_credentials_and_marks_removed(self):
        doc = self.make_mailbox_doc()

        response = self.post("newsletter-mailboxes-remove", {"mailbox_id": str(doc.pk)})

        data = json.loads(response.content)
        self.assertEqual(data["code"], 1)
        doc.reload()
        self.assertTrue(doc.removed)
        self.assertTrue(doc.paused)
        self.assertIsNone(doc.username)
        self.assertIsNone(doc.password_encrypted)

    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_changing_the_destination_requires_a_password(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        doc = self.make_mailbox_doc()

        response = self.post(
            "newsletter-mailboxes-update",
            form_data(password="", mailbox_id=str(doc.pk), host="other.example.com"),
        )

        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        mock_test.assert_not_called()  # the stored password was never sent anywhere
        doc.reload()
        self.assertEqual(doc.host, "imap.example.com")

    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_changing_the_username_requires_a_password(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        doc = self.make_mailbox_doc()

        response = self.post(
            "newsletter-mailboxes-update",
            form_data(password="", mailbox_id=str(doc.pk), username="new@example.com"),
        )

        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        mock_test.assert_not_called()
        doc.reload()
        self.assertEqual(doc.username, "u@example.com")

    @patch("apps.newsletters.mailboxes.validate_public_host")
    @patch("apps.newsletters.views.test_mailbox_connection")
    def test_changing_the_folder_reuses_the_stored_password(self, mock_test, mock_validate):
        mock_validate.return_value = set()
        mock_test.return_value = (True, None)
        doc = self.make_mailbox_doc()

        response = self.post(
            "newsletter-mailboxes-update",
            form_data(password="", mailbox_id=str(doc.pk), folder="Archive"),
        )

        data = json.loads(response.content)
        self.assertEqual(data["code"], 1)
        doc.reload()
        self.assertEqual(doc.folder, "Archive")
        called = mock_test.call_args[0][0]
        self.assertEqual(called["password"], "secret")
        self.assertEqual(called["folder"], "Archive")

    @patch("apps.newsletters.mailboxes.validate_public_host")
    def test_decrypt_failure_returns_a_user_error(self, mock_validate):
        mock_validate.return_value = set()
        doc = self.make_mailbox_doc()
        doc.password_encrypted = "not-a-valid-ciphertext"
        doc.save()

        response = self.post(
            "newsletter-mailboxes-update",
            form_data(password="", mailbox_id=str(doc.pk), folder="Archive"),
        )

        data = json.loads(response.content)
        self.assertEqual(data["code"], -1)
        self.assertIn("decrypt", data["message"].lower())

    def test_idor_another_user_cannot_see_or_change_mailboxes(self):
        doc = self.make_mailbox_doc()
        self.client.force_login(self.other_user)

        # List: no other user's mailboxes.
        response = self.client.get(reverse("newsletter-mailboxes"))
        data = json.loads(response.content)
        self.assertEqual(data["mailboxes"], [])

        # Update / test / pause / remove all fail to find the other user's mailbox.
        for name, extra in [
            ("newsletter-mailboxes-update", {"folder": "INBOX"}),
            ("newsletter-mailboxes-pause", {"paused": "1"}),
            ("newsletter-mailboxes-remove", {}),
        ]:
            payload = {"mailbox_id": str(doc.pk)}
            payload.update(extra)
            response = self.client.post(reverse(name), data=payload)
            self.assertEqual(json.loads(response.content)["code"], -1)

        doc.reload()
        self.assertFalse(doc.removed)
        self.assertFalse(doc.paused)

    def test_add_and_test_are_rate_limited_per_user(self):
        self.assertEqual(ratelimit_newsletter_mailbox().requests, 10)
        self.assertEqual(ratelimit_newsletter_mailbox().minutes, 60)
        # add, test and update all carry the per-user limiter.
        for view in (add_mailbox, test_mailbox, update_mailbox):
            self.assertEqual(view.ratelimit.requests, 10)
        request = MagicMock()
        request.user = MagicMock(pk=123)
        key = ratelimit_newsletter_mailbox().key_extra(request)
        self.assertIn("123", key)
        request.user.pk = 456
        self.assertNotEqual(key, ratelimit_newsletter_mailbox().key_extra(request))


@override_settings(
    NEWSLETTER_IMAP_USER_MAILBOXES=True,
    NEWSLETTER_IMAP_ENCRYPTION_KEY=TEST_KEY,
    NEWSLETTER_IMAP_ALLOW_PRIVATE_HOSTS=True,
    NEWSLETTER_IMAP_MAILBOXES=[
        {"host": "settings.example.com", "username": "s", "password": "p", "user": "newsletteruser"}
    ],
)
class Test_Poller(MailboxFixture, TestCase):
    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_poller_merges_settings_and_db_mailboxes(self, mock_ssl):
        settings_fake = FakeIMAP({1: build_raw(message_id="%s-settings@example.com" % self.guid_prefix)})
        db_fake = FakeIMAP({1: build_raw(message_id="%s-db@example.com" % self.guid_prefix)})
        mock_ssl.side_effect = [settings_fake, db_fake]

        doc = self.make_mailbox_doc(host="db.example.com", password_encrypted=encrypt_password("pw"))

        from apps.newsletters.imap import poll_newsletter_mailboxes

        poll_newsletter_mailboxes()

        self.assertEqual(MStory.objects(story_guid__startswith=self.guid_prefix).count(), 2)
        doc.reload()
        self.assertEqual(doc.last_new_count, 1)
        self.assertIsNotNone(doc.last_success_at)
        self.assertIsNone(doc.last_error)

    @patch("apps.newsletters.imap.imaplib.IMAP4_SSL")
    def test_poller_uses_the_timeout(self, mock_ssl):
        fake = FakeIMAP({1: build_raw(message_id="%s-timeout@example.com" % self.guid_prefix)})
        mock_ssl.return_value = fake

        with override_settings(NEWSLETTER_IMAP_TIMEOUT_SECONDS=42):
            from apps.newsletters.imap import poll_newsletter_mailboxes

            poll_newsletter_mailboxes()

        self.assertEqual(mock_ssl.call_args.kwargs["timeout"], 42)
