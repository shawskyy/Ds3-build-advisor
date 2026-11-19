import httpx
import pytest

from ds3_build_advisor.data.api import USER_AGENT, MugenMonkeyClient
from ds3_build_advisor.data.sample import spread_pages

BUILD = {"id": "1", "title": "Knight", "author": "SomePlayer", "user_id": "42", "level": 50}


class FakeClock:
    """Time that only moves when someone sleeps: lets us test waiting instantly."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(handler, clock=None, min_interval=3.0):
    clock = clock or FakeClock()
    return MugenMonkeyClient(
        min_interval=min_interval,
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )


def builds_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"count": 1, "ds3_builds": {"1": BUILD}})


def test_personal_fields_are_removed():
    with make_client(builds_handler) as client:
        page = client.get_builds_page(1)
    assert page.total_count == 1
    assert page.builds == [{"id": "1", "title": "Knight", "level": 50}]


def test_request_parameters_and_user_agent():
    seen = []

    def handler(request):
        seen.append(request)
        return builds_handler(request)

    with make_client(handler) as client:
        client.get_builds_page(7, per_page=100)
    assert seen[0].url.params["page"] == "7"
    assert seen[0].url.params["per_page"] == "100"
    assert seen[0].headers["User-Agent"] == USER_AGENT


def test_waits_between_requests():
    clock = FakeClock()
    with make_client(builds_handler, clock=clock, min_interval=3.0) as client:
        client.get_builds_page(1)  # first request: no wait
        clock.now += 1.0  # 1 s of work between the two calls
        client.get_builds_page(2)  # must wait the remaining 2 s
    assert clock.sleeps == [pytest.approx(2.0)]


def test_http_errors_are_raised():
    with (
        make_client(lambda request: httpx.Response(503)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.get_builds_page(1)


def test_planner_bundle_is_discovered_from_html():
    def handler(request):
        if request.url.path == "/darksouls3":
            html = '<script src="/assets/ds3application-abc123.js"></script>'
            return httpx.Response(200, text=html)
        assert request.url.path == "/assets/ds3application-abc123.js"
        return httpx.Response(200, text="DarkSouls3.Equipment.Ds3Ring=[];")

    with make_client(handler) as client:
        assert client.get_planner_bundle().startswith("DarkSouls3")


@pytest.mark.parametrize(
    ("last_page", "n_pages", "expected"),
    [(100, 5, [1, 26, 51, 75, 100]), (3, 10, [1, 2, 3]), (50, 1, [1])],
)
def test_spread_pages(last_page, n_pages, expected):
    assert spread_pages(last_page, n_pages) == expected
