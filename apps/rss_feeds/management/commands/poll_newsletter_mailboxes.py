"""Poll configured IMAP mailboxes for self-hosted email newsletters.

Usage:
    ./manage.py poll_newsletter_mailboxes [--mailbox USERNAME@HOST] [--dry-run]

``--dry-run`` lists the sender, subject and Message-ID of each new message and ingests
nothing. Without ``--mailbox`` every configured mailbox is polled.

The command lives under apps/rss_feeds (an installed app) only so Django discovers it; the
implementation is in apps/newsletters/imap.py, alongside the rest of the newsletter intake.
"""

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.newsletters.imap import poll_newsletter_mailboxes


class Command(BaseCommand):
    help = "Poll configured IMAP mailboxes and ingest new newsletters."

    def add_arguments(self, parser):
        parser.add_argument(
            "--mailbox",
            dest="mailbox",
            default=None,
            help="Poll only this mailbox, as USERNAME@HOST.",
        )
        parser.add_argument(
            "--dry-run",
            dest="dry_run",
            action="store_true",
            default=False,
            help="List sender, subject and Message-ID without ingesting.",
        )

    def handle(self, *args, **options):
        settings.LOG_TO_STREAM = True
        polled = poll_newsletter_mailboxes(
            mailbox_filter=options["mailbox"], dry_run=options["dry_run"]
        )
        self.stdout.write("Polled %s mailbox(es)." % polled)
