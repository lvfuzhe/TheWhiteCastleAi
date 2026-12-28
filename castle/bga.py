"""Local BGA import. Allowlisted HTTPS requests, isolated cookies and Windows DPAPI."""

import ctypes
import json
import os
import re
import socket
import threading
from http.cookiejar import CookieJar
from pathlib import Path
from urllib import error, parse, request

from . import bga_position
from .state import check

ORIGIN = "https://boardgamearena.com"
DENIED = "BGA 拒绝读取这场对局，请检查桌号和访问权限。"
LOGIN = "BGA 登录失败，请检查账号、密码或账号验证状态。"


def origin(url):
    parts = parse.urlsplit(url)
    host = parts.hostname or ""
    check(
        parts.scheme == "https"
        and parts.port in (None, 443)
        and parts.username is None
        and re.fullmatch(r"(?:[a-z0-9-]+\.)*boardgamearena\.com", host),
        "请输入有效的 BGA HTTPS 地址。",
    )
    return "https://" + host


def table_id(url):
    url = url.strip()
    origin(url)
    parts = parse.urlsplit(url)
    ids = parse.parse_qs(parts.query, keep_blank_values=True).get("table", [])
    check(
        len(url) <= 2048
        and re.fullmatch(r"/(table|tableview|(?:[0-9]+/)?thewhitecastle)/?", parts.path)
        and len(ids) == 1
        and re.fullmatch("[1-9][0-9]{0,17}", ids[0]),
        "请输入包含有效桌号的 BGA 对局链接。",
    )
    return ids[0]


def token(page):
    found = re.search(r"""\brequestToken\s*:\s*['"]([^'"]+)['"]""", page)
    check(found, "BGA 未返回登录会话，请重试。")
    return found[1]


def snapshot(page):
    for match in re.finditer(r'\{\s*"players"\s*:\s*\{', page):
        try:
            data, _ = json.JSONDecoder().raw_decode(page, match.start())
        except ValueError:
            continue
        if "castleRooms" in data and "gamestate" in data:
            return data
    raise ValueError("BGA 未提供游戏盘面，请确认该账号可以查看这场对局。")


class Redirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check(req.get_method() == "GET", DENIED)
        origin(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Client:
    def __init__(self):
        self.opener = self.create(request.ProxyHandler())

    @staticmethod
    def create(proxy):
        return request.build_opener(proxy, Redirect(), request.HTTPCookieProcessor(CookieJar()))

    def get(self, url, timeout=20):
        origin(url)
        with self.opener.open(
            request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout
        ) as response:
            return origin(response.geturl()), response.read().decode("utf8")

    def api(self, host, path, key, **form):
        origin(host)
        req = request.Request(
            host + path,
            parse.urlencode(form).encode(),
            {"User-Agent": "Mozilla/5.0", "X-Request-Token": key},
        )
        with self.opener.open(req, timeout=20) as response:
            result = json.load(response)
        check(str(result.get("status")) == "1", LOGIN if path.startswith("/account/") else DENIED)
        return result["data"]

    def login(self, user, password):
        proxy = request.getproxies().get("https") and not request.proxy_bypass("boardgamearena.com")
        fallback = proxy and os.getenv("Bga__AllowDirectFallback", "true").lower() != "false"
        try:
            host, page = self.get(ORIGIN + "/account", 6 if fallback else 20)
        except (error.URLError, TimeoutError) as exc:
            cause = getattr(exc, "reason", exc)
            if not fallback or not isinstance(cause, (ConnectionError, socket.gaierror, TimeoutError)):
                raise
            self.opener = self.create(request.ProxyHandler({}))
            host, page = self.get(ORIGIN + "/account")
        key = token(page)
        data = self.api(
            host,
            "/account/auth/loginUserWithPassword.html",
            key,
            username=user,
            password=password,
            remember_me="false",
            request_token=key,
        )
        check(data.get("success") in (True, "1"), LOGIN)
        self.host, page = self.get(host + "/account")
        self.key = token(page)

    def read(self, table, seed):
        info = self.api(self.host, "/table/table/tableinfos.html", self.key, id=table)
        check(
            str(info["id"]) == table
            and info["game_name"] == "thewhitecastle"
            and info["status"] in ("play", "asyncplay")
            and int(info["gameserver"]) > 0,
            "请选择正在进行的姬路城双人对局。",
        )
        path = f"/{int(info['gameserver'])}/thewhitecastle"
        host, page = self.get(self.host + path + "?table=" + table)
        data = snapshot(page)
        stage = int(data["gamestate"]["id"])
        check(stage in bga_position.STAGES, bga_position.UNSUPPORTED)
        history = []
        if stage not in (15, 20):
            history = self.api(
                host,
                path + "/thewhitecastle/notificationHistory.html",
                token(page),
                table=table,
                privateinc=0,
                history=1,
                **{"from": 1},
            )["data"]
        return bga_position.read(data, history, seed)


def dpapi(data, encrypt):
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("ptr", ctypes.c_void_p)]

    buf = ctypes.create_string_buffer(data)
    src, dst = Blob(len(data), ctypes.addressof(buf)), Blob()
    lib = ctypes.windll.crypt32
    func = lib.CryptProtectData if encrypt else lib.CryptUnprotectData
    if not func(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(dst.ptr, dst.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.ptr))


class Login:
    def __init__(self):
        self.lock = threading.Lock()
        self.client = self.user = self.password = None
        self.remember = os.name == "nt"
        self.storage_error = False
        self.path = Path(os.getenv("LOCALAPPDATA", Path.home())) / "TheWhiteCastleAi" / "login.bin"
        if os.name == "nt" and self.path.exists():
            try:
                self.user, self.password, self.remember = json.loads(dpapi(self.path.read_bytes(), False))
            except (OSError, ValueError, TypeError):
                self.storage_error = True

    def save(self):
        self.storage_error = False
        if not self.remember:
            self.password = None
        if os.name != "nt":
            self.storage_error = self.remember
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.user or not self.remember:
                self.path.unlink(missing_ok=True)
            raw = json.dumps([self.user, self.password, self.remember]).encode()
            temp = self.path.with_suffix(".tmp")
            temp.write_bytes(dpapi(raw, True))
            temp.replace(self.path)
        except OSError:
            self.storage_error = True

    def status(self, path, data):
        with self.lock:
            if path.endswith("/forget"):
                self.client = self.user = self.password = None
                self.save()
            elif path.endswith("/remember"):
                self.remember = bool(data["rememberPassword"])
                self.save()
            return {
                "username": self.user,
                "hasSession": self.client is not None,
                "hasSavedPassword": bool(self.password),
                "rememberPassword": self.remember,
                "storageError": self.storage_error,
            }

    def read(self, data):
        table = table_id(data["url"])
        seed = int(table) % 2147483647
        with self.lock:
            user = (data.get("username") or "").strip() or self.user
            entered = data.get("password") or ""
            check(user and len(user) <= 254 and len(entered) <= 1024, "请输入有效的 BGA 账号和密码。")
            self.remember = data.get("rememberPassword", self.remember)
            if not self.remember:
                self.save()
            password = entered or (self.password if user == self.user else None)
            try:
                if not entered and self.client and user == self.user:
                    try:
                        return table, seed, self.client.read(table, seed)
                    except ValueError as exc:
                        if str(exc) != DENIED or not password:
                            raise
                check(password, "请输入 BGA 密码以登录。")
                client = Client()
                client.login(user, password)
                self.client, self.user = client, user
                self.password = password if self.remember else None
                self.save()
                return table, seed, client.read(table, seed)
            except error.HTTPError as exc:
                raise ValueError(f"BGA 请求失败（HTTP {exc.code}）。") from None
            except (error.URLError, OSError):
                raise ValueError("无法连接 BGA，请检查网络、系统代理和证书设置。") from None
            except (KeyError, TypeError, IndexError, json.JSONDecodeError):
                raise ValueError("BGA 盘面数据不完整，请重试。") from None
