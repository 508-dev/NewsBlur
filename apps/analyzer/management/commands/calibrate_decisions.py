"""Calibrate the yes/no threshold for the decisions backend.

apps/analyzer/management/commands/calibrate_decisions.py: prints the raw P(yes) the configured
text backend gives for each (story, filter) pair, and, when the reader supplies labels, a
precision/recall/F1 sweep across thresholds plus the expected calibration error. It exists
because MATCH_THRESHOLD (0.6) was tuned for typesafe/jev-1.14, and every other backend, the
logprobs shim over a chat model included, has its own probabilities.

Run it against a handful of already-stored stories:

    python manage.py calibrate_decisions \
        --story-hashes "1:abc,2:def" \
        --filters "sports,politics" \
        --labels '{"1:abc": {"sports": 1, "politics": 0}, "2:def": {"sports": 0, "politics": 1}}'

--labels is a JSON object keyed by story hash, each value a {filter description: 0|1} object
(1 = "this story matches the filter"). Without --labels it just prints the probabilities so a
human can eyeball the separation and pick a threshold.
"""

import json
import math

from django.core.management.base import BaseCommand, CommandError

from apps.analyzer import jev
from apps.rss_feeds.models import MStory


def _precision(tp, fp):
    return tp / (tp + fp) if tp + fp else 0.0


def _recall(tp, fn):
    return tp / (tp + fn) if tp + fn else 0.0


def _f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _sweep(probabilities, descriptions, labels):
    """Print precision/recall/F1 and ECE across thresholds for the labelled pairs."""
    pairs = []
    for i, description in enumerate(descriptions):
        for story_hash, probability in probabilities.get("f%d" % i, {}).items():
            label = labels.get(story_hash, {}).get(description)
            if label is None:
                continue
            pairs.append((probability, label))
    if not pairs:
        return
    for threshold in [round(t * 0.05, 2) for t in range(2, 19)]:
        tp = fp = fn = tn = 0
        for probability, label in pairs:
            positive = probability >= threshold
            if label and positive:
                tp += 1
            elif label and not positive:
                fn += 1
            elif not label and positive:
                fp += 1
            else:
                tn += 1
        precision = _precision(tp, fp)
        recall = _recall(tp, fn)
        print(
            "  threshold %.2f  P %.3f  R %.3f  F1 %.3f  (tp %d fp %d fn %d tn %d)"
            % (threshold, precision, recall, _f1(precision, recall), tp, fp, fn, tn)
        )
    # Expected calibration error over 0.1-wide bins of the predicted probability.
    bins = {}
    for probability, label in pairs:
        bins.setdefault(math.floor(probability * 10) / 10.0, []).append((probability, 1 if label else 0))
    ece = 0.0
    for _centre, values in sorted(bins.items()):
        if not values:
            continue
        mean_pred = sum(probability for probability, _label in values) / len(values)
        mean_true = sum(label for _probability, label in values) / len(values)
        ece += (len(values) / len(pairs)) * abs(mean_pred - mean_true)
    print("  ECE %.3f over %d labelled pairs" % (ece, len(pairs)))


class Command(BaseCommand):
    help = "Print the decisions backend's yes/no probabilities and a threshold sweep."

    def add_arguments(self, parser):
        parser.add_argument(
            "--story-hashes", required=True, help="Comma-separated story hashes, e.g. '1:abc,2:def'."
        )
        parser.add_argument(
            "--filters", required=True, help="Comma-separated filter descriptions, e.g. 'sports,politics'."
        )
        parser.add_argument(
            "--labels",
            help="Optional JSON {story_hash: {filter description: 0|1}}.",
        )

    def handle(self, *args, **options):
        hashes = [h.strip() for h in options["story_hashes"].split(",") if h.strip()]
        descriptions = [f.strip() for f in options["filters"].split(",") if f.strip()]
        if not hashes:
            raise CommandError("No story hashes given")
        if not descriptions:
            raise CommandError("No filters given")

        labels = {}
        if options["labels"]:
            try:
                labels = json.loads(options["labels"])
            except ValueError as e:
                raise CommandError("--labels isn't valid JSON: %s" % e)

        stories = []
        for story_hash in hashes:
            try:
                story = MStory.objects.get(story_hash=story_hash)
            except MStory.DoesNotExist:
                raise CommandError("No story with hash %s" % story_hash)
            stories.append(
                {
                    "story_hash": story.story_hash,
                    "story_title": story.story_title or "",
                    "story_content": story.story_content_str or "",
                }
            )

        if jev._text_backend() != jev.BACKEND_LOGPROBS:
            raise CommandError(
                "calibrate_decisions measures the logprobs backend; set DECISIONS_BACKEND='logprobs' "
                "and DECISIONS_LOGPROBS_MODEL to a registry key first"
            )
        # Calibration wants the neutral description as written, so run the text classifier
        # directly rather than through classify_stories (which thresholds and describes).
        filters = [("f%d" % i, description) for i, description in enumerate(descriptions)]
        probabilities = jev._classify_text_logprobs(filters, stories, user_id=None)

        for i, description in enumerate(descriptions):
            for story in stories:
                probability = probabilities.get("f%d" % i, {}).get(story["story_hash"])
                if probability is None:
                    self.stdout.write("%s  |  %s  -> unscored" % (description, story["story_hash"]))
                else:
                    self.stdout.write(
                        "%s  |  %s  -> P(yes)=%.4f" % (description, story["story_hash"], probability)
                    )
        _sweep(probabilities, descriptions, labels)
