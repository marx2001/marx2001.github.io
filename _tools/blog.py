"""Local writing and checked preview. Never stages files, pushes, or deploys."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
POSTS = ROOT / "_posts"
LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
CACHE = LOCAL / "MrX-Preview" / hashlib.sha256(str(ROOT).encode()).hexdigest()[:10]
HOME = "http://127.0.0.1:4190/"
SECTIONS = {
    "sci-note": ("科研笔记", "sci-note_posts"),
    "sci-log": ("科研日志", "sci-log_posts"),
    "learning": ("学习", "learning"),
    "reading": ("阅读", "reading"),
    "writing": ("写作", "writing"),
    "life": ("生活", "life_posts"),
}


def new_post():
    for i, (slug, (name, _)) in enumerate(SECTIONS.items(), 1):
        print(f"{i}  {name}  {slug}")
    choice = input("栏目序号（回车选科研笔记） > ").strip() or "1"
    if choice not in map(str, range(1, len(SECTIONS) + 1)):
        raise ValueError("请选择 1 到 6。")
    category = list(SECTIONS)[int(choice) - 1]
    _, folder = SECTIONS[category]
    title = input("文章标题 > ").strip()
    if not title:
        raise ValueError("标题不能为空。")
    now = datetime.now()
    slug = input("网址简写（英文、数字或短横线，留空自动生成） > ").strip().lower()
    slug = slug or now.strftime("%H%M%S")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) or len(slug) > 80:
        raise ValueError("网址简写示例为 vasp-band，最长 80 个字符。")
    script = category == "sci-note" and input("收录到更多脚本笔记？输入 y 确认，默认否 > ").strip().lower() == "y"
    key = f"{now:%Y%m%d}-{slug}"
    path = POSTS / f"{now:%Y-%m-%d}-{slug}.md"
    url = f"/{folder}/{key}/"
    if any(key in header for _, header in headers()):
        raise ValueError(f"网址简写已使用，请换一个。{key}")
    template = (TOOLS / "文章模板.md").read_text("utf-8")
    text = template.replace("categories: sci-note", f"categories: {category}")
    text = text.replace("/sci-note_posts/20261226-example/", url)
    text = text.replace("2026-12-26", now.date().isoformat())
    if script:
        text = text.replace("# script_note: true", "script_note: true")
    text = text.replace('"在此填写文章标题"', json.dumps(title, ensure_ascii=False))
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(text)
    print(f"已创建 {path}\n预览地址 {HOME.rstrip('/')}{url}\n编辑保存后再运行预览。")


def headers():
    for post in POSTS.rglob("*"):
        if not post.is_file() or post.suffix.lower() not in {".md", ".markdown", ".html"}:
            continue
        with post.open(encoding="utf-8-sig") as src:
            lines = []
            if src.readline().strip() == "---":
                for line in src:
                    if line.strip() in ("---", "..."):
                        break
                    lines.append(line)
                else:
                    lines.clear()
            yield post, "".join(lines)


def privacy_check(post):
    # Print locations, never the possible value. A Git commit includes the source.
    patterns = {
        "疑似凭据": r"""系统密码|(?:密码|口令|密钥|秘钥|(?:\b|_)(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key))["']?\s*[:=：]\s*\S""",
        "本机目录": r"\b[A-Za-z]:[\\/]+(?:1_ML|论文|Users)[\\/]+",
    }
    lines = post.read_text("utf-8-sig").splitlines()
    for label, pattern in patterns.items():
        rule = re.compile(pattern, re.I)
        found = [i for i, line in enumerate(lines, 1) if rule.search(line)]
        if found:
            print(f"提交前检查 {post.name} 第 {found[0]} 行，共 {len(found)} 处{label}。构建过滤不会修改 Git 源文件。")


def preflight():
    for post, header in headers():
        privacy_check(post)
        if not header:
            raise ValueError(f"{post.name} 文件开头缺少成对的 ---")
        match = re.match(r"^(\d{4}-\d{1,2}-\d{1,2})-.+", post.stem)
        if not match:
            raise ValueError(f"{post.name} 请按 YYYY-MM-DD-name.md 命名")
        date = datetime.strptime(match[1], "%Y-%m-%d").date()
        if re.search(r"(?mi)^published:\s*false\b", header):
            print(f"已标记不发布  {post.name}")
        elif date > datetime.now().date():
            print(f"文件名日期在未来  {post.name}，请核对 date 和发布计划。")
        if not re.search(r"(?m)^permalink:", header):
            print(f"将使用自动生成的网址  {post.name}")


def build(destination):
    preflight()
    bundle = shutil.which("bundle")
    if not bundle:
        raise RuntimeError("找不到 Bundler。请参阅 _tools/README.md 安装 Ruby 和项目依赖。")
    log = CACHE / "build.log"
    env = dict(os.environ, JEKYLL_ENV="production", LANG="en_US.UTF-8")
    command = [bundle]
    if os.name == "nt":
        # Prefer Windows Bundler 2 when available, without requiring it on new machines.
        available = subprocess.run(["gem.cmd" if shutil.which("gem.cmd") else "gem", "list",
                                    "--local", "bundler", "--exact"], capture_output=True, text=True)
        if "2.6.9" in available.stdout:
            command.append("_2.6.9_")
    command += ["exec", "jekyll", "build", "--disable-disk-cache", "--destination", str(destination)]
    print("正在构建并检查，请稍候…", flush=True)
    with log.open("wb") as stream:
        job = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if job.returncode:
        lines = log.read_text("utf-8", errors="replace").splitlines()
        causes = [line for line in lines if any(k in line.lower() for k in
                  ("error", "fatal", "exception", "no such file", "denied", "failed", "错误", "重复", "标题"))]
        print("\n".join((causes or lines)[-6:]))
        raise RuntimeError(f"构建失败，详细日志见 {log}")
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(TOOLS / "check_site.py"),
                    str(destination)], cwd=ROOT, check=True)


def serving():
    try:
        with urlopen(HOME + "search-catalog.json", timeout=2) as response:
            return response.read()
    except OSError:
        return None


def preview(check_only=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="b-", dir=CACHE) as tmp:
        generated = Path(tmp) / "site"
        build(generated)
        if check_only:
            return
        # Only rotate this tool's verified cache. Never replace the repository or user files.
        live = CACHE / "site"
        old = Path(tmp) / "previous"
        for candidate in (generated, live, old):
            if candidate.is_symlink() or not candidate.resolve().is_relative_to(CACHE.resolve()):
                raise RuntimeError("缓存目录不符合预期。")
        running = serving()
        if running is not None and (not live.is_dir() or running != (live / "search-catalog.json").read_bytes()):
            raise RuntimeError("4190 已有另一个预览在运行。请先核对预览目录。")
        if live.exists():
            if not (live / "search-catalog.json").is_file():
                raise RuntimeError("缓存目录内有其他文件，已中止。")
            live.rename(old)
        try:
            generated.rename(live)
            if running is None:
                node = shutil.which("node") or Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe"
                if not Path(node).is_file():
                    raise RuntimeError("本机预览需要 Node.js 24 或更新版本。")
                log = CACHE / "preview.log"
                with log.open("ab") as stream:
                    server = subprocess.Popen([str(node), str(TOOLS / "visits/local.mjs"), str(live),
                                               str(LOCAL / "MrX-Blog-Visits"), "4190"], cwd=ROOT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                for _ in range(50):
                    if server.poll() is not None:
                        raise RuntimeError(f"预览启动失败，见 {log}")
                    if serving() is not None:
                        break
                    time.sleep(.1)
            if serving() != (live / "search-catalog.json").read_bytes():
                raise RuntimeError("未读到新版目录，请检查 4190 端口。")
        except Exception:
            if live.exists():
                live.rename(generated)
            if old.exists():
                old.rename(live)
            raise
    print("更新完成，请在浏览器打开或刷新", HOME)


if __name__ == "__main__":
    try:
        mode = sys.argv[1] if len(sys.argv) == 2 else ""
        if mode == "new":
            new_post()
        elif mode in ("check", "preview"):
            preview(check_only=mode == "check")
        else:
            raise ValueError("用法 python _tools/blog.py new | check | preview")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, EOFError) as error:
        print(f"操作未完成，未上传任何文件。{error}", file=sys.stderr)
        sys.exit(1)
