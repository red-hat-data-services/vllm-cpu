# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Optional

import aiohttp
import requests
from urllib3.util import parse_url

import vllm.envs as envs
from vllm.version import __version__ as VLLM_VERSION

_KiB_bytes = 1024
_MiB_bytes = 1024 * _KiB_bytes
_RESPONSE_READ_CHUNK_SIZE = 64 * _KiB_bytes


class MediaRequestDownloadSizeExceededError(ValueError):
    """Raised when all HTTP media downloads in one request exceed the limit."""


class MediaRequestDownloadBudget:
    """Thread-safe total of HTTP media bytes received for one request."""

    def __init__(self) -> None:
        self.used = 0
        self._lock = threading.Lock()

    def charge(self, size: int) -> None:
        limit_mb = envs.VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB
        if limit_mb <= 0:
            return
        limit = limit_mb * _MiB_bytes
        with self._lock:
            received = self.used + size
            if received > limit:
                raise MediaRequestDownloadSizeExceededError(
                    "Request media downloads exceed "
                    f"VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB={limit_mb:g} "
                    f"({received} bytes received).")
            self.used = received


def _append_chunk(
    chunks: list[bytes],
    chunk: bytes,
    request_budget: Optional[MediaRequestDownloadBudget] = None,
) -> None:
    if not chunk:
        return
    if request_budget is not None:
        request_budget.charge(len(chunk))
    chunks.append(chunk)


def _read_response_bytes(
    response: requests.Response,
    request_budget: Optional[MediaRequestDownloadBudget] = None,
) -> bytes:
    if request_budget is None:
        return response.content

    chunks: list[bytes] = []
    for chunk in response.iter_content(_RESPONSE_READ_CHUNK_SIZE):
        _append_chunk(chunks, chunk, request_budget)
    return b"".join(chunks)


async def _async_read_response_bytes(
    response: aiohttp.ClientResponse,
    request_budget: Optional[MediaRequestDownloadBudget] = None,
) -> bytes:
    if request_budget is None:
        return await response.read()

    chunks: list[bytes] = []
    async for chunk in response.content.iter_chunked(
            _RESPONSE_READ_CHUNK_SIZE):
        _append_chunk(chunks, chunk, request_budget)
    return b"".join(chunks)


class HTTPConnection:
    """Helper class to send HTTP requests."""

    def __init__(self, *, reuse_client: bool = True) -> None:
        super().__init__()

        self.reuse_client = reuse_client

        self._sync_client: Optional[requests.Session] = None
        self._async_client: Optional[aiohttp.ClientSession] = None

    def get_sync_client(self) -> requests.Session:
        if self._sync_client is None or not self.reuse_client:
            self._sync_client = requests.Session()

        return self._sync_client

    # NOTE: We intentionally use an async function even though it is not
    # required, so that the client is only accessible inside async event loop
    async def get_async_client(self) -> aiohttp.ClientSession:
        if self._async_client is None or not self.reuse_client:
            self._async_client = aiohttp.ClientSession(trust_env=True)

        return self._async_client

    def _validate_http_url(self, url: str):
        parsed_url = parse_url(url)

        if parsed_url.scheme not in ("http", "https"):
            raise ValueError("Invalid HTTP URL: A valid HTTP URL "
                             "must have scheme 'http' or 'https'.")

    def _headers(self, **extras: str) -> MutableMapping[str, str]:
        return {"User-Agent": f"vLLM/{VLLM_VERSION}", **extras}

    def get_response(
        self,
        url: str,
        *,
        stream: bool = False,
        timeout: Optional[float] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        allow_redirects: bool = True,
    ):
        self._validate_http_url(url)

        client = self.get_sync_client()
        extra_headers = extra_headers or {}

        return client.get(url,
                          headers=self._headers(**extra_headers),
                          stream=stream,
                          timeout=timeout,
                          allow_redirects=allow_redirects)

    async def get_async_response(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        allow_redirects: bool = True,
    ):
        self._validate_http_url(url)

        client = await self.get_async_client()
        extra_headers = extra_headers or {}

        return client.get(url,
                          headers=self._headers(**extra_headers),
                          timeout=timeout,
                          allow_redirects=allow_redirects)

    def get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
        request_budget: Optional[MediaRequestDownloadBudget] = None,
    ) -> bytes:
        with self.get_response(url,
                               stream=request_budget is not None,
                               timeout=timeout,
                               allow_redirects=allow_redirects) as r:
            r.raise_for_status()

            return _read_response_bytes(r, request_budget)

    async def async_get_bytes(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
        allow_redirects: bool = True,
        request_budget: Optional[MediaRequestDownloadBudget] = None,
    ) -> bytes:
        async with await self.get_async_response(
                url, timeout=timeout, allow_redirects=allow_redirects) as r:
            r.raise_for_status()

            return await _async_read_response_bytes(r, request_budget)

    def get_text(self, url: str, *, timeout: Optional[float] = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.text

    async def async_get_text(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.text()

    def get_json(self, url: str, *, timeout: Optional[float] = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.json()

    async def async_get_json(
        self,
        url: str,
        *,
        timeout: Optional[float] = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.json()

    def download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: Optional[float] = None,
        chunk_size: int = 128,
    ) -> Path:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            with save_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size):
                    f.write(chunk)

        return save_path

    async def async_download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: Optional[float] = None,
        chunk_size: int = 128,
    ) -> Path:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            with save_path.open("wb") as f:
                async for chunk in r.content.iter_chunked(chunk_size):
                    f.write(chunk)

        return save_path


global_http_connection = HTTPConnection()
"""
The global [`HTTPConnection`][vllm.connections.HTTPConnection] instance used
by vLLM.
"""
