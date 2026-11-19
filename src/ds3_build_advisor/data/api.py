"""Minimal, polite client for the public MugenMonkey API.

Politeness rules enforced here, not left to the caller:
  * one request at a time (the client is synchronous)
  * at least ``min_interval`` seconds between the end of a request and the
    start of the next one
  * an explicit timeout, so a stalled connection never hangs forever

Privacy rule enforced here too: the ``author`` and ``user_id`` fields are
removed from every build *before* it is returned, so personal identifiers
never reach the disk.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

BASE_URL = "https://mugenmonkey.com"
BUILDS_PATH = "/api/v0/ds3_builds"
PLANNER_PATH = "/darksouls3"

# Generic on purpose: identifies the kind of client without personal details.
USER_AGENT = "ds3-build-advisor/0.1 (student research project; one request at a time)"

PERSONAL_FIELDS = ("author", "user_id")

# The planner page loads a fingerprinted bundle, e.g. /assets/ds3application-<hash>.js.
# The hash changes whenever the site is redeployed, so we discover it from the HTML.
_BUNDLE_RE = re.compile(r'src="(/assets/ds3application-[0-9a-f]+\.js)"')


def strip_personal_fields(build: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``build`` without fields that identify a person."""
    return {key: value for key, value in build.items() if key not in PERSONAL_FIELDS}


@dataclass(frozen=True)
class BuildsPage:
    page: int
    per_page: int
    total_count: int  # total number of public builds on the server
    builds: list[dict[str, Any]]


class MugenMonkeyClient:
    def __init__(
        self,
        min_interval: float = 3.0,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # `transport`, `sleep` and `clock` are injectable so the tests can run
        # without network access and without actually waiting.
        self.min_interval = min_interval
        self._sleep = sleep
        self._clock = clock
        self._last_request_end: float | None = None
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    # -- context manager: `with MugenMonkeyClient() as client:` closes the connection
    def __enter__(self) -> MugenMonkeyClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # -- low level

    def _wait_turn(self) -> None:
        if self._last_request_end is None:
            return
        elapsed = self._clock() - self._last_request_end
        if elapsed < self.min_interval:
            self._sleep(self.min_interval - elapsed)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> httpx.Response:
        self._wait_turn()
        try:
            response = self._http.get(path, params=params)
        finally:
            # Measured even when the request fails, so errors are not retried in a burst.
            self._last_request_end = self._clock()
        response.raise_for_status()
        return response

    # -- public API

    def get_builds_page(self, page: int, per_page: int = 100) -> BuildsPage:
        """Fetch one page of public builds (page 1 = most recent)."""
        if page < 1:
            raise ValueError("pages start at 1")
        payload = self._get(BUILDS_PATH, params={"page": page, "per_page": per_page}).json()
        # The API returns builds as an object keyed by build id; we only need the values,
        # each build also carries its own "id" field.
        builds = [strip_personal_fields(build) for build in payload["ds3_builds"].values()]
        return BuildsPage(page=page, per_page=per_page, total_count=payload["count"], builds=builds)

    def get_planner_bundle(self) -> str:
        """Download the planner JavaScript bundle that embeds the item tables."""
        html = self._get(PLANNER_PATH).text
        match = _BUNDLE_RE.search(html)
        if match is None:
            raise RuntimeError("could not find the ds3application bundle in the planner page")
        return self._get(match.group(1)).text
