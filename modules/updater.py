import os
import json
import urllib.parse
import urllib.request
import urllib.error
import threading
import logging
from modules.version import __version__

logger = logging.getLogger(__name__)

# 默认检测地址：GitHub API。如果是国内环境，此地址可能较慢，但作为开源项目是标准做法。
DEFAULT_UPDATE_URL = "https://api.github.com/repos/KasumiKitsune/PhonTracer/releases/latest"
ALLOWED_FEED_HOST = "api.github.com"
ALLOWED_RELEASE_HOST = "github.com"
ALLOWED_RELEASE_PATH_PREFIX = "/KasumiKitsune/PhonTracer/"
FALLBACK_RELEASE_URL = "https://github.com/KasumiKitsune/PhonTracer/releases/latest"
MAX_RESPONSE_BYTES = 1024 * 1024  # 1 MiB
SETTINGS_FILE = os.path.expanduser("~/.phontracer_settings.json")


def _parse_trusted_https_url(url, allowed_host):
    """Parse and validate an HTTPS URL against a strict host allowlist."""
    if not isinstance(url, str) or not url:
        return None
    if "\\" in url:
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in url):
        return None

    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return None

    if parsed.scheme != "https":
        return None
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return None
    if port not in (None, 443):
        return None
    if parsed.hostname != allowed_host:
        return None
    if ".." in parsed.path.split("/"):
        return None

    return parsed


def validate_feed_url(url):
    """Validate that an update feed URL uses HTTPS and the trusted GitHub API host."""
    return _parse_trusted_https_url(url, ALLOWED_FEED_HOST) is not None


def validate_release_url(url):
    """Validate that a release/download URL uses HTTPS on github.com under this repository."""
    parsed = _parse_trusted_https_url(url, ALLOWED_RELEASE_HOST)
    if parsed is None:
        return False
    return parsed.path.startswith(ALLOWED_RELEASE_PATH_PREFIX)


class _StrictHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects that downgrade scheme or leave the feed host allowlist."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if not validate_feed_url(resolved):
            raise urllib.error.URLError("拒绝重定向到不受信任或非 HTTPS 的更新地址")
        return super().redirect_request(req, fp, code, msg, headers, resolved)

def get_ignored_version():
    """获取用户选择忽略的版本"""
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("ignored_version", "")
        except Exception as e:
            logger.error(f"读取设置文件失败: {e}")
    return ""

def save_ignored_version(version_str):
    """保存用户忽略的版本"""
    try:
        data = {}
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except Exception:
                    pass
        data["ignored_version"] = version_str
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"保存设置文件失败: {e}")

def is_new_version(current, latest):
    """对比版本号判定是否有更新"""
    # 过滤掉前导的 'v' 或 'V'
    c_str = current.lower().lstrip('v')
    l_str = latest.lower().lstrip('v')
    
    try:
        c_parts = [int(x) for x in c_str.split(".")]
        l_parts = [int(x) for x in l_str.split(".")]
        
        # 补齐长度差异，用0填充
        max_len = max(len(c_parts), len(l_parts))
        c_parts += [0] * (max_len - len(c_parts))
        l_parts += [0] * (max_len - len(l_parts))
        
        return l_parts > c_parts
    except ValueError:
        # 如果版本格式不规则，回退到普通字符串对比
        return c_str != l_str

def fetch_latest_release(url=DEFAULT_UPDATE_URL, timeout=5):
    """从网络请求获取最新的Release信息"""
    if not validate_feed_url(url):
        logger.error("拒绝请求不受信任或非法的更新检测地址")
        return None

    try:
        # GitHub API 必须包含 User-Agent 头，否则返回 403
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PhonTracerUpdater/1.0"}
        )
        opener = urllib.request.build_opener(_StrictHttpsRedirectHandler())
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                logger.error(f"更新响应体超过大小上限 ({MAX_RESPONSE_BYTES} bytes)，已拒绝解析")
                return None

            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                logger.error("更新响应格式非法，期望 JSON 对象")
                return None

            # 解析 GitHub API 返回结构
            tag_name = data.get("tag_name")
            html_url = data.get("html_url")
            body = data.get("body")
            published_at = data.get("published_at")

            # 如果是自定义 JSON，可能包含不同的字段，做一下兼容
            if isinstance(tag_name, str) and tag_name:
                latest_version = tag_name
            else:
                fallback_ver = data.get("latest_version")
                latest_version = fallback_ver if isinstance(fallback_ver, str) else ""

            raw_download_url = html_url if (html_url is not None and html_url != "") else data.get("download_url", "")
            if not validate_release_url(raw_download_url):
                logger.error("拒绝不受信任或非法的更新下载地址")
                return None

            raw_changelog = body if (body is not None and body != "") else data.get("changelog", "")
            if isinstance(raw_changelog, list):
                changelog = "\n".join(str(item) for item in raw_changelog)
            elif isinstance(raw_changelog, str):
                changelog = raw_changelog
            else:
                changelog = ""

            publish_date = published_at[:10] if isinstance(published_at, str) and published_at else ""

            return {
                "latest_version": latest_version,
                "download_url": raw_download_url,
                "changelog": changelog,
                "publish_date": publish_date
            }
    except Exception as e:
        logger.error(f"获取最新版本信息失败: {e}")
        return None

def check_for_updates_async(root, on_update_found=None, on_no_update=None, on_error=None, is_manual=False):
    """
    异步检查更新主入口。
    
    :param root: tkinter.Tk 根实例，用于跨线程调用 root.after
    :param on_update_found: 发现新版本时的回调，参数为 (latest_info)
    :param on_no_update: 未发现新版本时的回调，无参数
    :param on_error: 检测失败时的回调，参数为 (error_message)
    :param is_manual: 是否为手动触发。若为自动触发，会判断用户是否忽略了此版本。
    """
    def _safe_after(target_root, func):
        try:
            if target_root and target_root.winfo_exists():
                target_root.after(0, func)
        except Exception:
            pass

    def worker():
        info = fetch_latest_release()
        if not info:
            if on_error:
                _safe_after(root, lambda err="无法连接到更新服务器，请稍后重试。": on_error(err))
            return
            
        latest_ver = info.get("latest_version", "")
        if not latest_ver:
            if on_error:
                _safe_after(root, lambda err="解析更新数据失败。": on_error(err))
            return
            
        # 比对版本
        if is_new_version(__version__, latest_ver):
            # 如果是自动检测，判断是否被用户忽略
            if not is_manual and latest_ver == get_ignored_version():
                if on_no_update:
                    _safe_after(root, on_no_update)
                return
                
            if on_update_found:
                _safe_after(root, lambda info=info: on_update_found(info))
        else:
            if on_no_update:
                _safe_after(root, on_no_update)
                
    threading.Thread(target=worker, daemon=True).start()
