# Local embeddings for Discover

By default NewsBlur continues to use OpenAI `text-embedding-3-small`. Local embeddings are opt-in and are sent to the configured server; a compatible URL does not guarantee that server is private. Feed discovery requires a populated feed index, and related stories require indexed stories. The normal story keyword search is separate.

For an Ollama host, first create a CPU-only derivative (this reuses the existing model layers):

```text
FROM qwen3-embedding:0.6b
PARAMETER num_gpu 0
PARAMETER num_ctx 8192
```

Run `ollama create qwen3-embedding-cpu:0.6b -f Modelfile`. Pinning to CPU matters when a llama.cpp chat model runs with `fit = off`: an embedder occupying GPU memory can prevent the chat model from loading after idle. Ollama's host must be reachable from NewsBlur's containers; container localhost is not the host. Avoid exposing the service publicly.

Example settings, all optional and unset by default:

```python
EMBEDDINGS_BACKEND = "openai_compatible"
EMBEDDINGS_MODEL = "qwen3-embedding-cpu:0.6b"
EMBEDDINGS_BASE_URL = "http://ollama.internal:11434/v1"
EMBEDDINGS_API_KEY = "local"
EMBEDDINGS_DIMS = 1024
EMBEDDINGS_MAX_INPUT_TOKENS = 8192
EMBEDDINGS_QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
EMBEDDINGS_DOCUMENT_PREFIX = ""
EMBEDDINGS_SPACE_ID = "qwen3-embedding-cpu-0.6b-v1"
EMBEDDINGS_STORY_INDEX = "discover-stories-local-v1"
EMBEDDINGS_FEED_INDEX = "discover-feeds-local-v1"
EMBEDDINGS_SINGLE_SUBSCRIBER = True
```

Use a unique space ID when changing model revision, preprocessing, or vector meaning. Changing dimensions or model requires rebuilding **both** indexes; equal dimensions alone do not make models compatible. The default OpenAI story vectors are projected to 256 dimensions, whereas local vectors are stored at their configured full dimensions. The local input limit conservatively clips UTF-8 bytes; it is not the model's tokenizer and may clip earlier. Ollama's OpenAI endpoint accepted `dimensions=768` in a manual check, but NewsBlur does not rely on endpoint-specific dimension reduction. Nomic is a smaller English-oriented alternative; use 768 dimensions and its documented query/document prefixes. Test multilingual quality before choosing it.

## Offline rebuild and rollback

1. Stop or fence every discover indexing worker and prevent interactive discovery writes. Back up or record the current model configuration and both index names. Do not run a rebuild against a shared live stack without explicit approval.
2. Set the desired backend/model settings, but leave the old index names configured. Run `python manage.py rebuild_embeddings --user USERNAME --story-index NEW_STORY_INDEX --feed-index NEW_FEED_INDEX --workers-stopped`. The command requires this acknowledgement, refuses existing targets, and builds from that user's active subscriptions; it verifies dimensions, fingerprint and document counts. Failed runs leave their new indexes in place; choose new names on retry. It does not automatically import a popular catalogue.
3. After verifying the command's output, set both index names to the new names, restart web and workers, and resume discovery. The old indexes are never removed by the command. Rollback while workers are stopped means restoring the old model settings and index names together, then restarting; updates made since the rebuild may require another rebuild.

`EMBEDDINGS_SINGLE_SUBSCRIBER` defaults to false and permits indexing feeds with one subscriber when enabled. This only makes already-known feeds candidates; it does not produce a catalogue of new sites.

## Optional curated feed catalogue

The bundled `apps/discover/fixtures/popular_feeds.json` is a curated catalogue; inspect its categories and URLs first. Import a small explicit selection, never the whole file automatically:

```sh
python manage.py bootstrap_popular_feeds --type rss --category CATEGORY --limit 20 --skip-fetch
python manage.py index_popular_feeds_for_search --type rss --category CATEGORY --limit 20
```

These commands mutate the local database and the second sends feed metadata to the configured embedding endpoint. `--skip-fetch` avoids downloading feeds, so some browse results can be filtered as stale and lack stories. Indexing can create or link Feed rows. Use `--dry-run` first and review the selected entries; `--reindex` replaces existing feed vectors. A fresh single-user instance has little meaningful trending data. This import is independent of the Anthropic-based taxonomy-generation operations.

## Resource notes

A small host experiment on eight short public feed entries measured approximately 7.9 documents/s on CPU, excluding the first reload; longer texts and concurrent workloads will differ. Ollama reported about 2.86 GB allocated with 8192 context and zero VRAM; runner RSS was about 1.95 GB. The multilingual comparison was small and informal. Until the shared local-provider cost accounting change lands, local usage can show an incorrect non-zero estimate.
