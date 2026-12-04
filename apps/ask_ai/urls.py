from django.conf.urls import url

from . import views

urlpatterns = [
    url(r"^models$", views.ask_ai_models, name="ask-ai-models"),
    url(r"^warmup$", views.ask_ai_warmup, name="ask-ai-warmup"),
    url(r"^question$", views.ask_ai_question, name="ask-ai-question"),
    url(r"^transcribe$", views.transcribe_audio, name="ask-ai-transcribe"),
]
