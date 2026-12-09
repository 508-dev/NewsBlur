import logging
import os

# ===================
# = Server Settings =
# ===================

ADMINS = (("Samuel Clay", "samuel@newsblur.com"),)

SERVER_EMAIL = "server@newsblur.com"
HELLO_EMAIL = "hello@newsblur.com"
NEWSBLUR_URL = "https://localhost"
PUSH_DOMAIN = "localhost"
SESSION_COOKIE_DOMAIN = "localhost"

# ===================
# = Global Settings =
# ===================

DOCKERBUILD = True
DEBUG = False
DEBUG = True

# DEBUG_ASSETS controls JS/CSS asset packaging. Turning this off requires you to run
# `./manage.py collectstatic` first. Turn this on for development so you can see
# changes in your JS/CSS.
DEBUG_ASSETS = False  # Make sure to run `./manage.py collectstatic` first
DEBUG_ASSETS = True

# DEBUG_QUERIES controls the output of the database query logs. Can be rather verbose
# but is useful to catch slow running queries. A summary is also useful in cutting
# down verbosity.
DEBUG_QUERIES = DEBUG
DEBUG_QUERIES_SUMMARY_ONLY = True
DEBUG_QUERIES_SUMMARY_ONLY = False

MEDIA_URL = "/media/"
IMAGES_URL = "/imageproxy"
# Uncomment below to debug iOS/Android widget
# IMAGES_URL = 'https://haproxy/imageproxy'
SECRET_KEY = "YOUR SECRET KEY"
AUTO_PREMIUM_NEW_USERS = True
AUTO_PREMIUM_ARCHIVE_NEW_USERS = True
AUTO_PREMIUM_PRO_NEW_USERS = True
AUTO_PREMIUM = True
# AUTO_PREMIUM = False
if not AUTO_PREMIUM:
    AUTO_PREMIUM_NEW_USERS = False
    AUTO_PREMIUM_ARCHIVE_NEW_USERS = False
    AUTO_PREMIUM_PRO_NEW_USERS = False
AUTO_ENABLE_NEW_USERS = True
ENFORCE_SIGNUP_CAPTCHA = False
ENABLE_PUSH = False

PRO_MINUTES_BETWEEN_FETCHES = 15

CACHES = {
    "default": {
        "BACKEND": "django_redis.cache.RedisCache",
        "LOCATION": "redis://newsblur_db_redis:6579/6",
    },
}

EMAIL_BACKEND = "django.core.mail.backends.console.EmailBackend"

# Set this to the username that is shown on the homepage to unauthenticated users.
HOMEPAGE_USERNAME = "popular"

# Default username for dev autologin (only works when DEBUG=True)
DEV_AUTOLOGIN_USERNAME = "samuel"

# Google Reader OAuth API Keys
OAUTH_KEY = "www.example.com"
OAUTH_SECRET = "SECRET_KEY_FROM_GOOGLE"

S3_ACCESS_KEY = "XXX"
S3_SECRET = "SECRET"
S3_BACKUP_BUCKET = "newsblur-backups"
S3_PAGES_BUCKET_NAME = "pages-XXX.newsblur.com"
S3_ICONS_BUCKET_NAME = "icons-XXX.newsblur.com"
S3_AVATARS_BUCKET_NAME = "avatars-XXX.newsblur.com"

STRIPE_SECRET = "YOUR-SECRET-API-KEY"
STRIPE_PUBLISHABLE = "YOUR-PUBLISHABLE-API-KEY"

# ===============
# = Social APIs =
# ===============

FACEBOOK_APP_ID = "111111111111111"
FACEBOOK_SECRET = "99999999999999999999999999999999"
TWITTER_CONSUMER_KEY = "ooooooooooooooooooooo"
TWITTER_CONSUMER_SECRET = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
YOUTUBE_API_KEY = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"

# =============
# = Databases =
# =============

DATABASES = {
    "default": {
        "NAME": "newsblur",
        "ENGINE": "django_prometheus.db.backends.postgresql",
        #'ENGINE': 'django.db.backends.mysql',
        "USER": "newsblur",
        "PASSWORD": "newsblur",
        "HOST": "newsblur_db_postgres",
        "PORT": 5432,
    },
}

MONGO_DB = {"name": "newsblur", "host": "newsblur_db_mongo:29019"}
MONGO_ANALYTICS_DB = {
    "name": "nbanalytics",
    "host": "newsblur_db_mongo:29019",
}

MONGODB_SLAVE = {"host": "newsblur_db_mongo"}

# Celery RabbitMQ/Redis Broker
BROKER_URL = "redis://newsblur_db_redis:6579/0"
CELERY_RESULT_BACKEND = BROKER_URL
CELERY_WORKER_CONCURRENCY = 1

REDIS_USER = {"host": "newsblur_db_redis", "port": 6579}
REDIS_PUBSUB = {"host": "newsblur_db_redis", "port": 6579}
REDIS_STORY = {"host": "newsblur_db_redis", "port": 6579}
REDIS_SESSIONS = {"host": "newsblur_db_redis", "port": 6579}

CELERY_REDIS_DB_NUM = 4
SESSION_REDIS_DB = 5

ELASTICSEARCH_FEED_HOSTS = ["newsblur_db_elasticsearch:9200"]
ELASTICSEARCH_STORY_HOSTS = ["newsblur_db_elasticsearch:9200"]
ELASTICSEARCH_DISCOVER_HOSTS = ["newsblur_db_elasticsearch:9200"]

ELASTICSEARCH_FEED_HOST = "http://newsblur_db_elasticsearch:9200"
ELASTICSEARCH_STORY_HOST = "http://newsblur_db_elasticsearch:9200"
ELASTICSEARCH_DISCOVER_HOST = "http://newsblur_db_elasticsearch:9200"
BACKED_BY_AWS = {
    "pages_on_node": False,
    "pages_on_s3": False,
    "icons_on_s3": False,
}

# AI Provider API Keys
# Replace placeholders with real keys to enable AI features.
# AI classifiers (content + image filters) work automatically when
# a real Anthropic key is configured -- no billing setup needed.
OPENAI_API_KEY = "sk-svcacct-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
ANTHROPIC_API_KEY = "sk-ant-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
GOOGLE_GEMINI_API_KEY = "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
XAI_GROK_API_KEY = "xai-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
ELEVENLABS_API_KEY = "sk_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"  # Listen: stories read aloud

# --- T4: local speech -------------------------------------------------------
# Voice questions and Listen can also run on your own OpenAI-compatible speech
# server (e.g. speaches, which serves both /v1/audio/transcriptions and
# /v1/audio/speech) instead of OpenAI Whisper and ElevenLabs. Leave all of these
# commented out to keep today's behaviour. The node stream server
# (node/listen.coffee) reads the matching LISTEN_* values from node/.env.
# TRANSCRIPTION_BASE_URL = "http://speaches:8000/v1"  # voice questions (STT)
# TRANSCRIPTION_MODEL = "Systran/faster-whisper-small"
# TRANSCRIPTION_LANGUAGE = ""  # empty lets the model auto-detect
# LISTEN_TTS_PROVIDER = "openai_compatible"  # Listen (TTS)
# LISTEN_TTS_BASE_URL = "http://speaches:8000/v1"
# LISTEN_TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX"
# LISTEN_STORAGE = "local"  # keep generated MP3s on the node server instead of S3
# LISTEN_LOCAL_DIR = "listen_audio"
# LISTEN_LOCAL_TTL_SECONDS = None  # optional cleanup, off by default
# # Required when LISTEN_STORAGE is "local": signs /listen/audio/<key>.mp3 URLs.
# # A dedicated key, not SECRET_KEY, and node must get the same value from node/.env.
# # Generate one with: python -c "import secrets; print(secrets.token_hex(32))"
# LISTEN_URL_SIGNING_KEY = "put_the_same_64_hex_chars_in_node_.env"
ASK_AI_MODEL = "anthropic"  # Options: anthropic, openai, google, xai
BRIEFING_MODEL = "openai"  # Options: anthropic, openai, google, xai
WEBFEED_MODEL = "openai"  # Options: anthropic, openai, google, xai

# Ask AI, Daily Briefing and Web Feed can also run on your own model, served by anything
# that speaks the OpenAI Chat Completions API (Ollama, vLLM, llama.cpp, LM Studio,
# OpenRouter). AI filters, the Archive Assistant, voice questions and search embeddings
# still use the keys above.
# LOCAL_MODEL = {
#     "provider": "openai_compatible",
#     "model_id": "qwen2.5:7b",
#     "display_name": "Qwen 2.5 7B",
#     "vendor_display": "Ollama",
#     "base_url": "http://ollama:11434/v1",
#     "api_key": "",  # only if the server checks one
#     "extra_body": {"top_k": 40},  # optional request fields
#     "max_tokens_parameter": "max_tokens",  # optional non-streaming token limit field
#     "max_tokens_multiplier": 1,  # optional, work around thinking tokens included in max_tokens
#     "warmup": True,  # optional: allow speculative warm-up when a mobile client selects this model
# }
# ASK_AI_MODELS = {"local": LOCAL_MODEL}
# Route unavailable mobile model choices to the configured default.
# ASK_AI_UNAVAILABLE_MODEL_FALLBACK = True
# BRIEFING_MODELS = {"local": LOCAL_MODEL}
# ASK_AI_MODEL = BRIEFING_MODEL = WEBFEED_MODEL = "local"

# --- T2: local embeddings ---
# EMBEDDINGS_BACKEND = "openai_compatible"
# EMBEDDINGS_MODEL = "qwen3-embedding-cpu:0.6b"
# EMBEDDINGS_BASE_URL = "http://ollama.internal:11434/v1"
# EMBEDDINGS_API_KEY = "local"
# EMBEDDINGS_DIMS = 1024
# EMBEDDINGS_MAX_INPUT_TOKENS = 8192
# EMBEDDINGS_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
# EMBEDDINGS_DOCUMENT_PREFIX = ""
# EMBEDDINGS_SPACE_ID = "qwen3-embedding-cpu-0.6b-v1"
# EMBEDDINGS_STORY_INDEX = "discover-stories-local-v1"
# EMBEDDINGS_FEED_INDEX = "discover-feeds-local-v1"
# EMBEDDINGS_SINGLE_SUBSCRIBER = True

# --- T1: local decisions (AI prompt filters) ---
# By default AI prompt filters run on OpenRouter's Decisions API (typesafe/jev-1.14), scoring
# text and image filters at a threshold of 0.6. Point them at a local model instead:
#   DECISIONS_BACKEND = "logprobs"
#   DECISIONS_LOGPROBS_MODEL = "local"      # a key in ASK_AI_MODELS / BRIEFING_MODELS above
# The logprobs backend asks the chat model "yes or no" and reads the answer from its logprobs,
# so it needs no extra VRAM and no extra server. Image filters are scored separately:
#   DECISIONS_IMAGE_BACKEND = "vision"
#   DECISIONS_IMAGE_MODEL = "qwen3-vl"      # a vision registry key; see the GPU note below
# Other text backends: DECISIONS_BACKEND = "systemone" (TypeSafe Jev / openjev /v1/systemone)
# or "decisions" (OpenAI /v1/decisions), with DECISIONS_BASE_URL, DECISIONS_MODEL and
# DECISIONS_API_KEY. Every setting is optional and unset reproduces upstream.
#   # DECISIONS_MATCH_THRESHOLD = 0.6        # re-calibrate when the model changes
# Note: a vision model must run on CPU while the resident chat model fills the GPU, e.g. an
# Ollama model created with `PARAMETER num_gpu 0`; never place a vision model on the GPU while
# qwen-serve's model is loaded, or its next load fails.

# --- T3a: local task models ---
# Optional per-feature keys from ASK_AI_MODELS (preferred) or BRIEFING_MODELS.
# Leave unset to preserve each feature's existing provider and model. An explicit key selects
# that registry entry's model; the built-in "anthropic" entry is the Sonnet chat tier.
# AI_FEATURE_MODELS = {
#     "describe": "local",
#     "reorganize": "local",
#     "archive_assistant": "local",
#     "archive_categorize": "local",
#     "filter_describe": "local",
#     "global_shared": "local",
# }

# ===========
# = Logging =
# ===========

# Logging (setup for development)
LOG_TO_STREAM = True

if len(logging._handlerList) < 1:
    LOG_FILE = "~/newsblur/logs/development.log"
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)-12s: %(message)s",
        datefmt="%b %d %H:%M:%S",
        handler=logging.StreamHandler,
    )

MAILGUN_ACCESS_KEY = "key-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
MAILGUN_SERVER_NAME = "newsblur.com"

# --- Self-hosted email newsletters (IMAP polling) ---------------------------
# A self-hosted NewsBlur has no public webhook, so newsletters can be pulled from
# an IMAP mailbox instead of POSTed to /newsletters/receive. Leave all of these
# commented out to keep today's behaviour (webhook-only, @newsletters.newsblur.com).
#
# The domains a forwarding address may use, first one displayed in the web modal:
# NEWSLETTER_EMAIL_DOMAINS = ["newsletters.newsblur.com", "improvmx.newsblur.com"]
#
# Mailboxes to poll, one dict each (empty list = feature off). The password can be the
# dedicated mailbox's own password or an app password. Messages are fetched with BODY.PEEK[];
# only mark_seen=True writes the \Seen flag after a message is ingested.
#   host, username, password, user (NewsBlur username) are required.
#   port (default 993), ssl (default True, implicit TLS), starttls (default False),
#   folder (default "INBOX"), address (optional, shown in the UI), mark_seen (default False),
#   backfill_days (default 7) are optional.
#   Transport is secure by default: use ssl=True (or ssl=False with starttls=True). The server
#   certificate is verified against the system CA store (hostname included); set ca_file to a
#   private CA bundle if the server's CA is not in the store. A cleartext connection is refused
#   unless insecure=True, which is only for local test servers.
# NEWSLETTER_IMAP_MAILBOXES = [{
#     "host": "imap.example.com",
#     "port": 993,
#     "ssl": True,
#     # "starttls": True,   # use this instead of ssl for an implicit-TLS-less server
#     # "ca_file": "/etc/ssl/private-ca.pem",   # for a server signed by a private CA
#     "username": "newsletters@example.com",
#     "password": "an-app-password",
#     "folder": "INBOX",
#     "user": "your-username",
#     "address": "newsletters@example.com",
#     "mark_seen": False,
#     "backfill_days": 7,
#     # "insecure": True,   # only for a local test server with no TLS
# }]
#
# How often (seconds) the beat task polls the mailboxes above:
# NEWSLETTER_IMAP_POLL_SECONDS = 300
#
# Messages larger than this (bytes) are skipped without being fetched:
# NEWSLETTER_IMAP_MAX_MESSAGE_BYTES = 25 * 1024 * 1024
#
# Socket timeout (seconds) for every IMAP connection, settings mailboxes included:
# NEWSLETTER_IMAP_TIMEOUT_SECONDS = 30
#
# --- User-managed mailboxes (self-service in the Newsletters dialog) -------------
# Turn on the UI and the endpoints. When off, the endpoints 404 and the UI section is hidden.
# NEWSLETTER_IMAP_USER_MAILBOXES = True
#
# The Fernet key used to encrypt stored mailbox passwords, or a list of keys for rotation
# (the first one encrypts). Generate one with:
#   python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
# If the feature is on but this is missing, adding a mailbox is refused and the poller skips
# DB mailboxes.
# NEWSLETTER_IMAP_ENCRYPTION_KEY = "put-a-fernet-key-here"
#
# Ports users may enter, and the per-user mailbox cap:
# NEWSLETTER_IMAP_ALLOWED_PORTS = [993, 143]
# NEWSLETTER_IMAP_MAX_MAILBOXES_PER_USER = 5
#
# Let users enter LAN or private IMAP hosts (single-user self-hosters only):
# NEWSLETTER_IMAP_ALLOW_PRIVATE_HOSTS = True
#
# A global private-CA bundle for every mailbox; a per-mailbox ca_file in settings wins:
# NEWSLETTER_IMAP_CA_FILE = "/etc/ssl/private-ca.pem"

DO_TOKEN_LOG = "0000000000000000000000000000000000000000000000000000000000000000"
DO_TOKEN_FABRIC = "0000000000000000000000000000000000000000000000000000000000000000"

SERVER_NAME = "nblocalhost"
NEWSBLUR_URL = os.getenv("NEWSBLUR_URL", "https://localhost")

if NEWSBLUR_URL == "https://localhost":
    SESSION_COOKIE_DOMAIN = "localhost"

SESSION_ENGINE = "redis_sessions.session"

# CORS_ORIGIN_REGEX_WHITELIST = ('^(https?://)?(\w+\.)?nb.local\.com$', )

RECAPTCHA_SECRET_KEY = "0000000000000000000000000000000000000000"
IMAGES_SECRET_KEY = "0000000000000000000000000000000"

# APNS settings for token-based authentication
APNS_TEAM_ID = "XXXXXXXXXX"  # Apple Developer Team ID (10 characters)
APNS_KEY_ID = "XXXXXXXXXX"  # APNS Key ID (10 characters)
