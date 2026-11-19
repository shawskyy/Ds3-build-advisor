import json

import httpx
import pytest

from ds3_build_advisor.data.api import MugenMonkeyClient
from ds3_build_advisor.data.collect import collect, retry_delay, with_retries
from ds3_build_advisor.data.storage import load_pages


def fake_server(total: int, per_page: int, fail_first: dict[int, int] | None = None):
    """A fake API with `total` builds. `fail_first[page] = n` makes a page fail n times."""
    fail_first = dict(fail_first or {})
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        calls.append(page)
        if fail_first.get(page, 0) > 0:
            fail_first[page] -= 1
            return httpx.Response(503)
        start = (page - 1) * per_page
        ids = range(start, min(start + per_page, total))
        builds = {str(i): {"id": str(i), "author": "x", "level": 10} for i in ids}
        return httpx.Response(200, json={"count": total, "ds3_builds": builds})

    return handler, calls


def run(tmp_path, handler, **kwargs):
    with MugenMonkeyClient(
        min_interval=0, transport=httpx.MockTransport(handler), sleep=lambda s: None
    ) as client:
        return collect(client, tmp_path, per_page=10, sleep=lambda s: None, **kwargs)


def test_collects_every_page(tmp_path):
    handler, calls = fake_server(total=35, per_page=10)
    summary = run(tmp_path, handler)
    builds = load_pages(tmp_path)
    assert sorted(int(b["id"]) for b in builds) == list(range(35))
    assert all("author" not in b for b in builds)
    assert summary["pages_on_disk"] == 4
    assert calls == [1, 2, 3, 4]


def test_resume_skips_pages_on_disk(tmp_path):
    handler, _ = fake_server(total=35, per_page=10)
    run(tmp_path, handler)
    handler, calls = fake_server(total=35, per_page=10)
    run(tmp_path, handler)
    assert calls == [1]  # page 1 is always refreshed to read the total count


def test_keeps_going_while_pages_are_full(tmp_path):
    # The count says 30 (3 pages) but a 4th page exists: builds were added mid-crawl.
    def handler(request):
        page = int(request.url.params["page"])
        n = 10 if page <= 4 else 0
        builds = {f"{page}-{i}": {"id": f"{page}-{i}"} for i in range(n)}
        return httpx.Response(200, json={"count": 30, "ds3_builds": builds})

    run(tmp_path, handler)
    assert len(load_pages(tmp_path)) == 40


def test_transient_errors_are_retried(tmp_path):
    handler, calls = fake_server(total=20, per_page=10, fail_first={2: 2})
    run(tmp_path, handler)
    # page 2 fails twice then succeeds; it is full, so page 3 is checked (and is empty)
    assert calls == [1, 2, 2, 2, 3]
    assert len(load_pages(tmp_path)) == 20


def test_gives_up_after_max_retries(tmp_path):
    handler, _ = fake_server(total=20, per_page=10, fail_first={2: 99})
    with pytest.raises(httpx.HTTPStatusError):
        run(tmp_path, handler, max_retries=2)
    # page 1 was saved before the failure, so a later run resumes from page 2
    assert json.loads((tmp_path / "page_00001.json").read_text())["page"] == 1


def test_client_errors_are_not_retried():
    attempts = []

    def call():
        attempts.append(1)
        request = httpx.Request("GET", "https://x")
        raise httpx.HTTPStatusError("404", request=request, response=httpx.Response(404))

    with pytest.raises(httpx.HTTPStatusError):
        with_retries(call, sleep=lambda s: None)
    assert len(attempts) == 1


def test_retry_after_header_is_respected():
    request = httpx.Request("GET", "https://x")
    response = httpx.Response(429, headers={"Retry-After": "120"})
    error = httpx.HTTPStatusError("429", request=request, response=response)
    assert retry_delay(error, attempt=0, base=10) == 120
    assert retry_delay(httpx.ConnectTimeout("slow"), attempt=2, base=10) == 40
