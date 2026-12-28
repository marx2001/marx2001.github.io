"""Validate a built Jekyll site locally or before uploading the Pages artifact."""

import argparse
import hashlib
import json
import posixpath
import re
import sys
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

SITE = "https://marx2001.github.io/"
SECTIONS = ("life", "sci-log", "sci-note", "learning", "reading", "writing")
PAGES = (*SECTIONS, "archive", "search", "code", "topics", "about", "projects",
         "publications", "research", "graph", "ask", "saved")
REDIRECTS = {
    "Learning.html": "/learning/",
    "learning/20260316-linear-algebra-1.html": "/learning/20260316math",
}
IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".avif", ".ico"}


class Page(HTMLParser):
    """Read real elements, ignoring escaped examples in code listings."""

    def __init__(self, text):
        super().__init__()
        self.links = []
        self.ids = set()
        self.noindex = False
        self.no_search = False
        self.redirect = None
        self.downloads = []
        self.script = None
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "article" and "data-no-search" in attr:
            self.no_search = True
        if attr.get("id"):
            self.ids.add(attr["id"])
        if tag == "a" and attr.get("name"):
            self.ids.add(attr["name"])
        if tag == "meta":
            content = attr.get("content", "")
            if attr.get("name", "").lower() == "robots":
                self.noindex |= "noindex" in re.split(r"[,\s]+", content.lower())
            if attr.get("http-equiv", "").lower() == "refresh":
                self.redirect = content.partition("=")[2].strip()
        for key in ("href", "src", "action", "data-catalog", "data-index"):
            if attr.get(key):
                self.links.append(attr[key])
        self.links.extend(re.findall(r"""url\(['"]?([^'")]+)""", attr.get("style", "")))
        if tag == "a" and "source-name" in attr.get("class", "").split():
            self.script = attr["href"]

    def handle_data(self, text):
        if self.script:
            match = re.search(r"\b[a-f0-9]{64}\b", text)
            if match:
                self.downloads.append((self.script, match[0]))
                self.script = None

    def handle_endtag(self, tag):
        if tag == "article":
            self.script = None


def spellings(value):
    # Historical URLs sometimes contain literal spaces, %20 or %2520.
    for _ in range(3):
        yield value
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded


class Site:
    def __init__(self, root):
        self.files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
        self.folded = {name.casefold(): name for name in self.files}
        self.pages = {}
        self.errors = []
        self.links = 0

    def resolve(self, path):
        for variant in spellings(path):
            name = posixpath.normpath("/" + variant).lstrip("/")
            index = posixpath.join(name, "index.html")
            options = [index] if variant.endswith("/") else [name, name + ".html", index]
            # Prefer exact matches. Windows may merge /Learning/ and /learning/.
            for option in options:
                if option in self.files:
                    return option
            for option in options:
                if option.casefold() in self.folded:
                    return self.folded[option.casefold()]
        return None

    def check_files(self):
        total = sum(path.stat().st_size for path in self.files.values())
        print(f"Published site: {total / 1e6:.2f} MB of 1000 MB budget ({total / 1e7:.1f}%)")
        if total >= 1_000_000_000:
            self.errors.append("Site exceeds the Pages size budget")
        elif total >= 800_000_000:
            print("Warning: over 80% of the Pages size budget", file=sys.stderr)
        required = ["learning/lesson-search.json", "assets/js/lesson-motion.js", "index.html", "robots.txt", "search.json", "search-catalog.json",
                    *REDIRECTS, *(f"{name}/index.html" for name in PAGES)]
        for name in required:
            if name not in self.files or not self.files[name].stat().st_size:
                self.errors.append(f"Missing or empty: {name}")

        if "robots.txt" in self.files:
            rules = self.files["robots.txt"].read_text("utf-8-sig")
            rules = [line.partition("#")[0].strip().lower() for line in rules.splitlines()]
            if list(filter(None, rules)) != ["user-agent: *", "disallow: /"]:
                self.errors.append("robots.txt must disallow all crawlers")

        for name, path in self.files.items():
            lower = name.casefold()
            if lower in {"sitemap.xml", "report.html", "feed.xml", "rss.xml", "atom.xml"} or lower.startswith("_tools/") or lower.endswith((".sqlite", ".sqlite-shm", ".sqlite-wal")):
                self.errors.append(f"Unintended public file: {name}")
            if lower.endswith((".html", ".xml", ".json", ".txt")):
                text = path.read_text("utf-8-sig")
                if "系统密码" in text or re.search(r"\b[A-Za-z]:[\\/]+(?:Users|1_ML|论文)[\\/]+", text, re.I):
                    self.errors.append(f"Review private installation note or local path: {name}")
            if lower.startswith("img/") and path.suffix.lower() not in IMAGES:
                self.errors.append(f"Non-image file under img/: {name}")
            if lower.startswith(("academic-cv-", "phd-application-", "博士申请", "tmp/", "output/")) \
                    or re.search(r"简历|个人陈述|(?:^|/)(?:cv|resume)(?:[./_-]|$)", lower):
                self.errors.append(f"Private document or build output: {name}")
            if not lower.endswith(".html"):
                continue
            if "application/atom+xml" in text or "application/rss+xml" in text:
                self.errors.append(f"Unexpected subscription link: {name}")
            page = self.pages[name] = Page(text)
            if "post-body" in page.ids:
                prose = re.sub(r"<(pre|code|style|script)\b.*?</\1>", "", text, flags=re.S)
                if re.search(r"\$[^$\n<>]{1,150}\$", prose):
                    print(f"Review possible unrendered dollar math: {name}", file=sys.stderr)
            if name in REDIRECTS:
                if page.redirect != REDIRECTS[name] or not self.resolve(page.redirect):
                    self.errors.append(f"Invalid legacy redirect: {name}")
            if not page.noindex:
                self.errors.append(f"Missing robots noindex: {name}")

    def check_links(self):
        archive = set()
        for name, page in self.pages.items():
            base = urljoin(SITE, quote(name))
            for href in set(page.links):
                target = urlsplit(urljoin(base, href))
                if target.hostname not in {"marx2001.github.io", "localhost", "127.0.0.1"}:
                    continue
                self.links += 1
                dest = self.resolve(target.path)
                if not dest:
                    self.errors.append(f"{name}: missing target {href}")
                elif name == "archive/index.html":
                    archive.add(dest)
                if dest in self.pages and target.fragment:
                    if self.pages[dest].ids.isdisjoint(spellings(target.fragment)):
                        self.errors.append(f"{name}: missing anchor {href}")
        return archive

    def check_search(self, archive):
        articles = {name for name, page in self.pages.items() if "post-body" in page.ids}
        for name in articles - archive:
            self.errors.append(f"Missing from archive: {name}")
        if "search.json" not in self.files:
            return
        entries = json.loads(self.files["search.json"].read_text("utf-8-sig"))
        if not articles or not entries:
            self.errors.append("No articles or search entries")

        indexed = set()
        for entry in entries:
            route = entry["url"]
            if entry.get("category") not in SECTIONS or not entry.get("title", "").strip():
                self.errors.append(f"Check category and title: {route}")
            if not isinstance(entry.get("content"), str):
                self.errors.append(f"Missing article body: {route}")
                continue
            name = self.resolve(route)
            if name not in articles or name in indexed:
                self.errors.append(f"Missing or duplicate search target: {route}")
                continue
            indexed.add(name)
            # JS String.slice and the search plugin both count UTF-16 code units.
            content = entry["content"].encode("utf-16-le")
            previous = -1
            for section in entry["sections"]:
                offset = section["start"] * 2
                if section["id"] not in self.pages[name].ids:
                    self.errors.append(f"Search target not found: {route}#{section['id']}")
                if offset < previous or not content.startswith(section["title"].encode("utf-16-le"), offset):
                    self.errors.append(f"Invalid section offset: {route}#{section['id']}")
                previous = offset
        for name in articles:
            if self.pages[name].no_search == (name in indexed):
                self.errors.append(f"Unexpected search visibility: {name}")

        if "search-catalog.json" in self.files:
            catalog = json.loads(self.files["search-catalog.json"].read_text("utf-8-sig"))
            fields = ("title", "url", "date", "category", "tags")
            if catalog != [{key: entry[key] for key in fields} for entry in entries]:
                self.errors.append("Lightweight search catalog differs from full index")
        print(f"{len(indexed)} articles, {sum(len(e['sections']) for e in entries)} indexed sections")

    def check_knowledge(self):
        name = "learning/concepts.json"
        if name not in self.files:
            self.errors.append("Missing knowledge index")
            return
        raw = self.files[name].read_text("utf-8-sig")
        data = json.loads(raw)
        terms, chapters = data["terms"], data["chapters"]
        if "search/index.html" not in self.files:
            self.errors.append("Missing Search page")
            return
        search = self.files["search/index.html"].read_text("utf-8-sig")
        if not re.search(r'<section id="graph"[^>]*aria-label="站内文章图谱"[^>]*>', search) or re.search(r'<section id="graph"[^>]+hidden', search):
            self.errors.append("The article graph must appear on the Search landing page")
        visible = set()
        for key, subject in data["subjects"].items():
            ids = subject["chapters"]
            if not ids or any(chapters.get(i, {}).get("subject") != key for i in ids):
                self.errors.append(f"Empty or broken subject: {key}")
            visible.update(ids)
        if not terms or not chapters or chapters.keys() != visible:
            self.errors.append("Missing or unreachable knowledge entries")
        found = set()
        for key, chapter in chapters.items():
            path = self.resolve(chapter["url"])
            if path not in self.pages or not chapter["terms"]:
                self.errors.append(f"Invalid chapter {key}")
                continue
            # A stray pipe in inline mathematics can turn a definition into a table.
            content = self.files[path].read_text("utf-8-sig")
            rendered = dict(re.findall(r'<h2 id="([a-z]+\d+)">[^<]*</h2>\s*<p>([^<]*)</p>', content))
            if chapter.get("question"):
                order = chapter.get("path", [])
                if not order or not set(order).issubset(chapter["terms"]) or "thread" not in self.pages[path].ids:
                    self.errors.append(f"Missing or broken concept path: {key}")
            for term in chapter["terms"]:
                entry = terms[term]
                if term in found or term not in self.pages[path].ids or entry["chapter"] != key or not entry["definition"].strip():
                    self.errors.append(f"Broken term or definition: {key}/{term}")
                if unescape(rendered.get(term, "")).strip() != entry["definition"]:
                    self.errors.append(f"Graph definition differs from the note: {key}/{term}")
                found.add(term)
                for target in entry["related"]:
                    if target not in terms or term not in terms[target]["related"]:
                        self.errors.append(f"Broken relation: {term} -> {target}")
        if found != terms.keys():
            self.errors.append("Unlisted knowledge entries")
        for path, file in self.files.items():
            if not path.startswith("learning/notes/") and path not in (name, "learning/index.html"):
                continue
            if file.suffix.lower() in (".pdf", ".djvu", ".epub", ".zip") or (
                file.suffix in (".html", ".json") and
                re.search(r"file:///|\b[a-z]:[\\/]|原文索引|申博", file.read_text("utf-8-sig"), re.I)
            ):
                self.errors.append(f"Check private study material: {path}")
        print(f"{len(data['subjects'])} subjects, {len(chapters)} chapters, {len(found)} terms")

    def check_lessons(self):
        from check_lessons import check_lessons
        check_lessons(self)

    def check_scripts(self):
        if "code/index.html" not in self.pages:
            return
        downloads = self.pages["code/index.html"].downloads
        scripts = {name for name in self.files if name.startswith("code/files/")}
        listed = {self.resolve(href) for href, _ in downloads}
        if len(scripts) < 34 or listed != scripts or len(listed) != len(downloads):
            self.errors.append("Check archived scripts against the code library and its SHA-256 list")
        for href, expected in downloads:
            target = self.resolve(href)
            if target and hashlib.sha256(self.files[target].read_bytes()).hexdigest() != expected:
                self.errors.append(f"SHA-256 mismatch: {href}")
        print(f"{len(downloads)} published script hashes")

    def check(self):
        self.check_files()
        archive = self.check_links()
        self.check_search(archive)
        self.check_scripts()
        self.check_knowledge()
        self.check_lessons()
        print(f"{len(self.pages)} HTML pages, {self.links} internal references, {len(self.errors)} errors")
        for error in sorted(self.errors):
            print(error, file=sys.stderr)
        return int(bool(self.errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=Path("_site"))
    root = parser.parse_args().site
    if not root.is_dir():
        parser.error(f"Build directory not found: {root}")
    sys.exit(Site(root).check())
