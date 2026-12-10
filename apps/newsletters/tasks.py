"""Newsletter tasks: periodic IMAP polling for self-hosted newsletter intake."""

from django.conf import settings

from newsblur_web.celeryapp import app
from utils import log as logging

from apps.newsletters.imap import poll_newsletter_mailboxes


@app.task(name="poll-newsletter-mailboxes")
def PollNewsletterMailboxes():
    # A no-op when no mailboxes are configured (the default). apps/newsletters/tasks.py
    settings.LOG_TO_STREAM = True
    mailboxes = poll_newsletter_mailboxes()
    logging.debug(" ---> IMAP poll complete, %s mailbox(es) polled" % mailboxes)
