"""直播/动态流缓冲复用与回收回归测试（全 fake，不触网）。"""

import asyncio
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import aiohttp
from aiohttp.test_utils import TestServer

from app.engine.const import (
    TRANSPORT_STATE_PAUSED,
    TRANSPORT_STATE_PLAYING,
    TRANSPORT_STATE_STOPPED,
)
from app.engine.dlna.device_server import DeviceServer
from app.engine.dlna.media_buffer import MediaBuffer
from app.engine.dlna.renderer import DLNARenderer


class _FakeContent:
    def __init__(self, body: bytes):
        self._body = body

    async def iter_chunked(self, _n: int):
        if self._body:
            yield self._body


class _FakeResponse:
    def __init__(self, status: int = 200, headers=None, body: bytes = b""):
        self.status = status
        self.headers = headers or {}
        self.content = _FakeContent(body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _AwaitableResponse:
    def __init__(self, resp):
        self._resp = resp

    def __await__(self):
        async def _coro():
            return self._resp

        return _coro().__await__()

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *args):
        return False


class _FakeSession:
    """替代 aiohttp.ClientSession，记录 HEAD/GET 次数并依次返回响应体。"""

    def __init__(self, head_headers: dict, get_bodies: list[bytes]):
        self.head_headers = head_headers
        self.get_bodies = list(get_bodies)
        self.get_headers: dict = {}
        self.head_count = 0
        self.get_count = 0

    def request(self, method: str, _url: str, **_kwargs):
        if method.upper() == "HEAD":
            self.head_count += 1
            return _AwaitableResponse(
                _FakeResponse(200, dict(self.head_headers))
            )
        self.get_count += 1
        body = self.get_bodies.pop(0) if self.get_bodies else b""
        return _AwaitableResponse(
            _FakeResponse(200, dict(self.get_headers), body)
        )


def _renderer(udn: str = "udn-1", **overrides) -> SimpleNamespace:
    values = {
        "udn": udn,
        "friendly_name": udn,
        "current_uri": "",
        "next_uri": "",
        "transport_state": TRANSPORT_STATE_STOPPED,
        "speaker": None,
        "_track_duration": 0.0,
        "_accumulated_time": 0.0,
        "event_manager": SimpleNamespace(has_subscribers=lambda: True),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def _wait_buffer(server: DeviceServer, url: str) -> tuple[str, MediaBuffer]:
    for _ in range(200):
        bid = server._url_to_buffer.get(url)
        buf = server._media_buffers.get(bid) if bid else None
        if buf and (buf.download_complete or buf.error):
            assert buf.error is None
            return bid, buf
        await asyncio.sleep(0.01)
    raise AssertionError("缓冲下载未在预期时间内完成")


UGP_HEADERS = {
    "Content-Type": "audio/mpeg",
    "Cache-Control": "no-cache",
    "contentFeatures.dlna.org": "DLNA.ORG_OP=00",
}


def test_ugp_replay_creates_new_buffer_and_blocks_duration_probe():
    async def _main():
        first = b"FIRST-STREAM" * 100
        second = b"SECOND-STREAM" * 100
        session = _FakeSession(UGP_HEADERS, [first, second])
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: session
        url = "http://192.168.1.99:8095/ugp/pl123.mp3?player_id=member1"
        renderer = _renderer("udn-1", current_uri=url)
        server.renderers["udn-1"] = renderer

        server.start_buffering(url, "udn-1")
        first_id, first_buf = await _wait_buffer(server, url)
        assert session.get_count == 1
        assert first_buf.unknown_length is True
        assert first_buf.cacheable is False
        assert first_buf.is_non_reusable is True

        # EOF 会把 total_size 改写为 681317 一类实际大小，仍不得嗅探旧时长
        assert first_buf.total_size == len(first)
        assert await server.probe_duration(url) == 0.0

        renderer.transport_state = TRANSPORT_STATE_PLAYING
        first_url = server.create_proxy_url(url, "udn-1")
        first_token = first_url.rsplit("/", 1)[1]
        assert server._proxy_tokens[first_token][0] == first_id
        first_buf.served = True

        # 播完后保持 STOPPED，MA 仍保留 GENA 订阅；下一次 SetAVTransportURI 必须重新拉流
        renderer.transport_state = TRANSPORT_STATE_STOPPED
        assert server._buffer_is_in_use(first_id) is False
        server.start_buffering(url, "udn-1")

        second_id, second_buf = await _wait_buffer(server, url)
        assert second_id != first_id
        assert first_id not in server._media_buffers
        assert session.get_count == 2
        assert bytes(second_buf.data) == second
        assert server._buffer_created_time.get(second_id, 0) > 0

        second_url = server.create_proxy_url(url, "udn-1")
        second_token = second_url.rsplit("/", 1)[1]
        assert server._proxy_tokens[second_token][0] == second_id
        assert await server.probe_duration(url) == 0.0
        server._cleanup_all_buffers()

    asyncio.run(_main())


def test_proxy_request_marks_served_and_replay_serves_new_stream():
    async def _main():
        first = b"A" * 3000
        second = b"B" * 4000
        session = _FakeSession(UGP_HEADERS, [first, second])
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: session
        url = "http://192.168.1.99:8095/ugp/pl123.mp3?player_id=member1"
        renderer = _renderer("udn-1", current_uri=url)
        server.renderers["udn-1"] = renderer

        server.start_buffering(url, "udn-1")
        first_id, first_buf = await _wait_buffer(server, url)
        assert first_buf.served is False

        proxy_url = server.create_proxy_url(url, "udn-1")
        async with TestServer(server.app) as test_server:
            proxy_path = urlsplit(proxy_url).path
            test_url = f"http://{test_server.host}:{test_server.port}{proxy_path}"
            async with aiohttp.ClientSession() as client:
                async with client.get(test_url) as resp:
                    assert resp.status == 200
                    assert await resp.read() == first
        assert first_buf.served is True

        renderer.transport_state = TRANSPORT_STATE_STOPPED
        server.start_buffering(url, "udn-1")
        second_id, second_buf = await _wait_buffer(server, url)
        assert second_id != first_id
        assert session.get_count == 2

        second_proxy_url = server.create_proxy_url(url, "udn-1")
        async with TestServer(server.app) as test_server:
            proxy_path = urlsplit(second_proxy_url).path
            test_url = f"http://{test_server.host}:{test_server.port}{proxy_path}"
            async with aiohttp.ClientSession() as client:
                async with client.get(test_url) as resp:
                    assert resp.status == 200
                    assert await resp.read() == second
        assert second_buf.served is True
        server._cleanup_all_buffers()

    asyncio.run(_main())


def test_short_prebuffered_stream_reused_before_first_play():
    async def _main():
        session = _FakeSession(UGP_HEADERS, [b"tiny-tts"])
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: session
        url = "http://192.168.1.99:8095/ugp/short.mp3?player_id=member2"
        renderer = _renderer("udn-2", current_uri=url)
        server.renderers["udn-2"] = renderer

        server.start_buffering(url, "udn-2")
        buffer_id, buf = await _wait_buffer(server, url)
        assert buf.download_complete is True
        assert buf.served is False

        proxy_url = server.create_proxy_url(url, "udn-2")
        token = proxy_url.rsplit("/", 1)[1]
        assert server._proxy_tokens[token][0] == buffer_id
        assert session.get_count == 1

        # 另一台音箱预缓冲同一路刚完成但未服务过的直播流时仍共享缓冲
        second = _renderer("udn-2b", current_uri=url)
        server.renderers["udn-2b"] = second
        server.start_buffering(url, "udn-2b")
        assert server._url_to_buffer[url] == buffer_id
        assert session.get_count == 1
        server._cleanup_all_buffers()

    asyncio.run(_main())


def test_dynamic_fixed_length_nostore_url_is_rebuilt_after_play():
    async def _main():
        body = b"dynamic" * 100
        headers = {
            "Content-Type": "audio/mpeg",
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
        }
        session = _FakeSession(headers, [body, body])
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: session
        url = "http://192.168.1.99:8095/tts/fixed-path.mp3"
        renderer = _renderer("udn-3", current_uri=url)
        server.renderers["udn-3"] = renderer

        server.start_buffering(url, "udn-3")
        first_id, first_buf = await _wait_buffer(server, url)
        assert first_buf.unknown_length is False
        assert first_buf.cacheable is False
        assert first_buf.is_non_reusable is True

        renderer.transport_state = TRANSPORT_STATE_PLAYING
        first_url = server.create_proxy_url(url, "udn-3")
        assert first_url != url
        first_buf.served = True
        renderer.transport_state = TRANSPORT_STATE_STOPPED

        second_url = server.create_proxy_url(url, "udn-3")
        token = second_url.rsplit("/", 1)[1]
        second_id = server._proxy_tokens[token][0]
        assert second_id != first_id
        await _wait_buffer(server, url)
        assert session.get_count == 2
        server._cleanup_all_buffers()

    asyncio.run(_main())


def test_static_file_reuse_share_pause_resume_unchanged():
    async def _main():
        body = b"static-song" * 100
        headers = {
            "Content-Type": "audio/mpeg",
            "Content-Length": str(len(body)),
            "Accept-Ranges": "bytes",
        }
        session = _FakeSession(headers, [body])
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: session
        url = "http://192.168.1.99:8000/song.mp3"
        r1 = _renderer("udn-a", current_uri=url, transport_state=TRANSPORT_STATE_PLAYING)
        r2 = _renderer("udn-b", current_uri=url)
        server.renderers.update({"udn-a": r1, "udn-b": r2})

        server.start_buffering(url, "udn-a")
        buffer_id, buf = await _wait_buffer(server, url)
        assert buf.is_non_reusable is False
        buf.served = True

        server.start_buffering(url, "udn-b")
        assert server._url_to_buffer[url] == buffer_id
        assert session.get_count == 1
        proxy_b = server.create_proxy_url(url, "udn-b")
        token_b = proxy_b.rsplit("/", 1)[1]
        assert server._proxy_tokens[token_b][0] == buffer_id

        r1.transport_state = TRANSPORT_STATE_STOPPED
        server.start_buffering(url, "udn-a")
        assert server._url_to_buffer[url] == buffer_id
        assert session.get_count == 1

        r1.transport_state = TRANSPORT_STATE_PAUSED
        r1._accumulated_time = 12.0
        proxy_resume = server.create_proxy_url(url, "udn-a")
        token_resume = proxy_resume.rsplit("/", 1)[1]
        assert server._proxy_tokens[token_resume][0] == buffer_id
        server._cleanup_all_buffers()

    asyncio.run(_main())


def test_stopped_served_buffer_released_despite_gena_subscriber():
    server = DeviceServer("127.0.0.1", 8200)
    server._max_buffer_memory = 1
    url = "http://192.168.1.99:8095/ugp/pl123.mp3?player_id=member1"
    buf = MediaBuffer(url)
    buf.unknown_length = True
    buf.served = True
    buf.download_complete = True
    buf.total_size = 100
    buf.data = b"x" * 100
    server._media_buffers["old"] = buf
    server._url_to_buffer[url] = "old"
    server._buffer_created_time["old"] = time.time() - 3600
    renderer = _renderer(
        "r",
        current_uri=url,
        transport_state=TRANSPORT_STATE_STOPPED,
        event_manager=SimpleNamespace(has_subscribers=lambda: True),
    )
    server.renderers["r"] = renderer

    assert server._buffer_is_in_use("old") is False
    server._cleanup_by_storage()
    assert "old" not in server._media_buffers

    # 刚预缓冲、尚未 Play 的窗口仍需保护
    fresh = MediaBuffer(url)
    fresh.unknown_length = True
    fresh.served = False
    fresh.download_complete = False
    server._media_buffers["fresh"] = fresh
    server._url_to_buffer[url] = "fresh"
    server._buffer_created_time["fresh"] = time.time()
    assert server._buffer_is_in_use("fresh") is True
    buf.cleanup()
    fresh.cleanup()


def test_stop_releases_incomplete_live_buffers_and_cancels_downloads(monkeypatch):
    async def _main():
        server = DeviceServer("127.0.0.1", 8200)
        server._get_proxy_session = lambda: _FakeSession({}, [])
        tasks = []
        for index in range(5):
            url = f"http://192.168.1.99:8095/ugp/pl123.mp3?player_id=m{index}"
            buf = MediaBuffer(url)
            buf.unknown_length = True
            buf._download_task = asyncio.create_task(asyncio.sleep(3600))
            tasks.append(buf._download_task)
            server._media_buffers[f"old-{index}"] = buf
            server._url_to_buffer[url] = f"old-{index}"
            server._buffer_created_time[f"old-{index}"] = time.time()
            server.renderers[f"udn-{index}"] = _renderer(
                f"udn-{index}",
                current_uri=url,
                transport_state=TRANSPORT_STATE_PLAYING,
            )

        assert server._reserved_buffer_memory() == 5 * 64 * 1024 * 1024
        for index in range(5):
            server.renderers[f"udn-{index}"].transport_state = TRANSPORT_STATE_STOPPED
            server.release_live_buffer_for_renderer(f"udn-{index}")
        await asyncio.sleep(0)
        assert server._media_buffers == {}
        assert all(task.cancelled() or task.done() for task in tasks)

        async def _noop_download(_self, _session):
            return None

        monkeypatch.setattr(MediaBuffer, "start_download", _noop_download)
        for index in range(5):
            server.start_buffering(
                f"http://192.168.1.99:8095/ugp/pl123.mp3?player_id=new{index}",
                f"udn-{index}",
            )
        assert len(server._media_buffers) == 5
        assert server._reserved_buffer_memory() <= server._max_buffer_memory
        assert all("player_id=new" in buf.remote_url for buf in server._media_buffers.values())
        server._cleanup_all_buffers()

    asyncio.run(_main())


class _FakeSpeaker:
    did = "did-test"

    async def pause(self):
        return True

    async def stop(self):
        return True


def test_renderer_pause_keeps_buffer_but_stop_and_reset_release():
    renderer = DLNARenderer("udn-test", "speaker-test", _FakeSpeaker())
    released = []
    renderer.abort_proxy_func = lambda _udn: None
    renderer.release_buffer_func = released.append

    asyncio.run(renderer.pause())
    assert released == []

    asyncio.run(renderer.stop())
    assert released == ["udn-test"]

    renderer.transport_state = TRANSPORT_STATE_STOPPED
    released.clear()
    asyncio.run(renderer.reset_to_idle())
    assert released == ["udn-test"]
