from unittest.mock import patch

import pytest

from eval.agent import call, run
from shopsense import ChatError, ask


def test_agent():
    assert all(run().values())


def test_bound():
    reply = call("search_products", {"query": "foo"})
    reply["tool_calls"] *= 7
    with patch("shopsense.complete", return_value=reply), pytest.raises(ChatError):
        ask("test", [], None, None)


def test_rate_limit():
    with (
        patch("shopsense.settings", return_value=("dummy", "dummy")),
        patch("shopsense.requests.post") as post,
    ):
        post.return_value.status_code = 429
        with pytest.raises(ChatError, match="rate limit"):
            ask("test", [], None, None)
