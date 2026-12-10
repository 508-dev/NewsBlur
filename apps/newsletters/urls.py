from django.conf.urls import url

from apps.newsletters import views

urlpatterns = [
    url(r"^receive/?$", views.newsletter_receive, name="newsletter-receive"),
    url(r"^story/(?P<story_hash>[\w:]+)/?$", views.newsletter_story, name="newsletter-story"),
    url(r"^mailboxes/?$", views.list_mailboxes, name="newsletter-mailboxes"),
    url(r"^mailboxes/add/?$", views.add_mailbox, name="newsletter-mailboxes-add"),
    url(r"^mailboxes/update/?$", views.update_mailbox, name="newsletter-mailboxes-update"),
    url(r"^mailboxes/test/?$", views.test_mailbox, name="newsletter-mailboxes-test"),
    url(r"^mailboxes/pause/?$", views.pause_mailbox, name="newsletter-mailboxes-pause"),
    url(r"^mailboxes/remove/?$", views.remove_mailbox, name="newsletter-mailboxes-remove"),
]
