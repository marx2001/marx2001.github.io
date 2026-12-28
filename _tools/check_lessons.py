"""Check the built lesson player against the same graph used by Learning."""

import json
import re
from pathlib import Path


BASE = "assets/lessons/"
PAGE_SIZE = 9


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    result = json.loads(path.read_text("utf-8-sig"))
    _require(isinstance(result, dict) and result, "expected a nonempty object")
    return result


def _check_cues(clip):
    cues = clip["cues"]
    _require(isinstance(cues, list) and cues, "missing cues")
    last = -1
    for cue in cues:
        start, label, text = cue
        _require(type(start) is int and start > last, "invalid or unordered cue time")
        _require(label.strip() and text.strip(), "empty cue")
        last = start
    _require(cues[0][0] == 0, "first cue must start at zero")
    if not clip["special"] or "duration" in clip:
        _require(type(clip["duration"]) is int and last < clip["duration"], "cue beyond duration")


def _graph_page(graph, scope, key, clip, catalogs):
    subjects, chapters, terms = graph["subjects"], graph["chapters"], graph["terms"]
    kind, center, number = key.split("-")
    page, pages = clip["page"], clip["pages"]
    _require(number == str(page), "key and page disagree")
    if kind == "s":
        _require(scope == center, "wrong subject manifest")
        entry, labels = subjects[center], chapters
        # A chapter can be published as text before its lessons are ready.
        ordered = [c for c in entry["chapters"] if c in catalogs]
        ordered.sort(key=lambda c: not chapters[c].get("featured"))
    elif kind == "c":
        _require(scope == center, "wrong chapter manifest")
        entry, labels = chapters[center], terms
        ordered = list(dict.fromkeys(entry.get("path", []) + entry["terms"]))
    else:
        _require(kind == "t" and terms[center]["chapter"] == scope, "wrong term manifest")
        entry, labels = terms[center], terms
        ordered = entry["related"]
        first, separator, role = clip["cues"][0][2].partition("\n")
        _require(first == entry["definition"] and separator and role.strip(),
                 "first cue must match the graph definition and include its use")

    _require(entry["title"] == clip["title"], "center title differs from graph")
    _require(pages == (len(ordered) + PAGE_SIZE - 1) // PAGE_SIZE, "wrong page count")
    expected = ordered[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
    _require(clip["nodes"] == expected, "node order or page differs from graph")
    frames, cues = clip["frames"], clip["cues"]
    _require(len(frames) == len(cues), "frame and cue counts differ")
    shown = []
    for i, (frame, cue) in enumerate(zip(frames, cues)):
        node, badge, heading = frame
        _require(all(isinstance(x, str) for x in frame) and heading.strip(), "invalid frame")
        if i == 0:
            _require(not node and heading == entry["title"], "incorrect opening frame")
        if node:
            _require(node in expected and labels[node]["title"] == heading == cue[1],
                     f"frame {i + 1} does not match node {node}")
            shown.append(node)
        else:
            intro = kind == "s" and i == 0 and cue[1] == "从这里开始"
            _require(intro or cue[1] == heading or (heading == entry["title"] and cue[1] == badge),
                     f"frame {i + 1} and cue title differ")
    # Narrative order can differ from the clockwise order of the diagram.
    _require(sorted(shown) == sorted(expected), "missing or repeated node in narration")

    group = catalogs[scope]
    siblings = {f"{kind}-{center}-{n}" for n in range(1, pages + 1)}
    _require(siblings <= group.keys(), "missing page in manifest")
    if kind != "s":
        companions = (siblings - {key}) | {k for k in group if k.startswith("c-") and k != key}
        actual = {k for k in clip["more"] if not group[k]["special"]}
        _require(actual == companions, "wrong companion pages")


def _check_search(site, graph, catalogs):
    search = _read(site.files["learning/lesson-search.json"])
    _require(search["chapters"].keys() == graph["chapters"].keys(), "incomplete chapter index")
    clips = {key: clip for group in catalogs.values() for key, clip in group.items()}
    source = {(key, at): (heading, body) for key, clip in clips.items()
              for at, heading, body in clip["cues"]}
    seen = set()
    for key, at, heading, body in search["cues"]:
        if isinstance(body, list):
            term, detail = body
            body = graph["terms"][term]["definition"] + ("\n" + detail if detail else "")
        _require(source.get((key, at)) == (heading, body), f"stale search link {key} at {at}")
        seen.add((heading, body))
    _require(seen == set(source.values()), "some captions are missing from search")
    specials = search["special"]
    _require(set(specials) == {k for k, v in clips.items() if v["special"]}, "missing principle film")
    for key, (owner, title) in specials.items():
        _require(key in clips[owner]["more"] and title == clips[key]["title"], f"wrong owner: {key}")
    print(f"{len(source)} timed captions, {len(seen)} distinct passages in search")


def check_lessons(site):
    """Append actionable errors to the Site report, including any skipped files."""
    catalogs = {}
    try:
        graph = _read(site.files["learning/concepts.json"])
        for name, path in site.files.items():
            if name.startswith(BASE) and name.endswith(".json"):
                catalogs[path.stem] = _read(path)
    except (KeyError, OSError, ValueError) as error:
        site.errors.append(f"Unable to load lesson manifests: {error}")
        return

    # Compare to source manifests, not all subjects or chapters in the knowledge base.
    source = Path(__file__).resolve().parents[1] / BASE
    missing = {p.stem for p in source.glob("*.json")} - catalogs.keys()
    if missing or not catalogs:
        site.errors.append(f"Missing lesson manifests in build: {sorted(missing) or 'all'}")

    media = set()
    lessons = 0
    for scope, group in catalogs.items():
        prefix = "s" if scope in graph["subjects"] else "c"
        if f"{prefix}-{scope}-1" not in group:
            site.errors.append(f"Missing overview: {scope}.json")
        for key, clip in group.items():
            try:
                _require(re.fullmatch(r"[a-z0-9-]+", key), "invalid lesson key")
                _require(type(clip["special"]) is bool and clip["title"].strip(), "invalid lesson")
                page, pages = clip["page"], clip["pages"]
                _require(type(page) is type(pages) is int and 1 <= page <= pages, "invalid page")
                more = clip["more"]
                _require(isinstance(more, list) and key not in more and len(set(more)) == len(more)
                         and set(more) <= group.keys(), "unknown, duplicate or self companion")
                _check_cues(clip)
                if clip["special"]:
                    path = f"{BASE}{scope}/{key}.mp4"
                    media.add(path)
                    size = clip["bytes"]
                    _require(type(size) is int and size > 0 and site.files[path].stat().st_size == size,
                             "missing or incomplete film")
                else:
                    _graph_page(graph, scope, key, clip, catalogs)
                    lessons += 1
            except (KeyError, ValueError, AttributeError, IndexError, TypeError, OSError) as error:
                site.errors.append(f"Invalid lesson {scope}.json / {key}: {error}")
    try:
        _check_search(site, graph, catalogs)
    except (KeyError, ValueError, AttributeError, IndexError, TypeError, OSError) as error:
        site.errors.append(f"Invalid lesson search index: {error}")
    extra = sorted(p for p in site.files if p.startswith(BASE) and p.endswith(".mp4") and p not in media)
    if extra:
        site.errors.append(f"Unexpected lesson videos ({len(extra)}): {extra[:3]}")
    print(f"{lessons} graph lessons, {len(media)} principle videos")
