"""Session-scoped fixture generation for tests that need a real sklearn artifact."""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sentiment.pkl"


def _create_sentiment_pkl() -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts = [
        "this movie was great", "excellent film loved it", "amazing performance",
        "wonderful story", "best movie ever", "highly recommend",
        "terrible movie hated it", "awful film boring", "worst movie ever",
        "complete waste of time", "very bad film", "do not watch",
    ]
    labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))])
    pipeline.fit(texts, labels)

    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    with open(FIXTURE, "wb") as f:
        pickle.dump(pipeline, f)


def pytest_configure(config):
    if not FIXTURE.exists():
        _create_sentiment_pkl()


@pytest.fixture(autouse=True)
def reset_rate_limiters():
    """Clear in-process rate limiter state before each test to prevent cross-test bleed."""
    try:
        from serveasy.adapters.http.middleware.rate_limit import LIMITS
        for limiter in LIMITS.values():
            if hasattr(limiter, "_events"):
                limiter._events.clear()
    except Exception:
        pass
    yield


@pytest.fixture(autouse=True)
def _cli_tests_write_to_tmp_models(request, tmp_path, monkeypatch):
    """CLI tests deploy for real (writer, routes file). Point them at a throwaway models dir
    so they never leave files in the developer's ./models."""
    if request.node.fspath.basename.startswith("test_cli"):
        monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
