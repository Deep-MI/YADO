"""The YADO model zoo: the README table as model list, and download of a model on first use.

Standard library only: the published images run this code with Python 3.10 and no extra packages.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
OUTPUT = REPO / "output"
BEGIN, END = "<!-- model-zoo:begin -->", "<!-- model-zoo:end -->"

# | [<name>](<url>) | <description cells> | <md5> |   (any spacing inside the cells)
_ROW = re.compile(
    r"\|\s*\[(?P<name>[^\]]+)\]\((?P<url>[^)\s]+)\)\s*"
    r"\|(?P<cells>(?:[^|]*\|)*?)\s*(?P<md5>[0-9a-fA-F]{32})\s*\|\s*"
)
_SEPARATOR = re.compile(r"\|(\s*:?-+:?\s*\|)+\s*")


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    md5: str
    cells: tuple[tuple[str, str], ...]  # (header, value) of the other cells, for --list-models


def _cell_text(cell: str) -> str:
    return re.sub(r"\s*<br\s*/?>\s*", " ", cell).strip()


def load_models(readme: Path = README) -> dict[str, Model]:
    """Parse the table between the model-zoo markers of the README (rules: docs/model-zoo.md)."""
    lines = [line.strip() for line in readme.read_text(encoding="utf-8").splitlines()]
    try:
        begin, end = lines.index(BEGIN), lines.index(END)
    except ValueError:
        raise ValueError(f"{readme}: the model zoo markers {BEGIN} and {END} are missing") from None
    rows = [(i + 1, line) for i, line in enumerate(lines[begin + 1 : end], start=begin + 1) if line]
    if len(rows) < 2 or not _SEPARATOR.fullmatch(rows[1][1]):
        raise ValueError(f"{readme}:{begin + 1}: the model zoo table needs a header row and a separator row")
    header = [_cell_text(c) for c in rows[0][1].strip("|").split("|")][1:-1]  # without Checkpoint and MD5
    models = {}
    for number, line in rows[2:]:
        match = _ROW.fullmatch(line)
        if match is None:
            raise ValueError(
                f"{readme}:{number}: model zoo row does not parse; expected "
                f"| [<name>](<url>) | ... | <MD5, 32 hex digits> |, got: {line}"
            )
        name, url = match["name"].strip(), match["url"]
        zip_name = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        if zip_name != f"{name}.zip":
            raise ValueError(f"{readme}:{number}: link text {name!r} does not match the file {zip_name!r}")
        if name in models:
            raise ValueError(f"{readme}:{number}: model {name!r} is listed twice")
        cells = [_cell_text(c) for c in match["cells"].split("|")[:-1]]
        if len(cells) != len(header):
            raise ValueError(f"{readme}:{number}: {len(cells) + 2} cells, but the header has {len(header) + 2}")
        models[name] = Model(name, url, match["md5"].lower(), tuple(zip(header, cells)))
    return models


def format_models(models: dict[str, Model]) -> str:
    """The model list as an aligned table, with the README's column headers."""
    first = next(iter(models.values()))
    table = [["Model", *(h for h, _ in first.cells)], *([m.name, *(v for _, v in m.cells)] for m in models.values())]
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    return "\n".join("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in table)


def is_model_name(run: str, models: dict[str, Model]) -> str | None:
    """The model name that -r refers to, if it is not an existing directory: `<name>` or `output/<name>`."""
    path = os.path.normpath(run)
    parent, name = os.path.split(path)
    if name in models and (parent in ("", "output") or Path(parent).resolve() == OUTPUT):
        return name
    return None


def _progress(done: int, total: int, last: list[int]) -> None:
    if sys.stderr.isatty():
        text = f"{done / 2**20:.0f} MiB" + (f" of {total / 2**20:.0f} MiB ({100 * done // total}%)" if total else "")
        print(f"\r  {text}", end="", file=sys.stderr, flush=True)
    elif total and 100 * done // total >= last[0] + 10:  # logs: one line per 10%
        last[0] = 100 * done // total // 10 * 10
        print(f"  {last[0]}% of {total / 2**20:.0f} MiB", file=sys.stderr, flush=True)


def ensure_model(name: str, models: dict[str, Model], root: Path = OUTPUT) -> Path:
    """Return <root>/<name>, downloading and unpacking the model first if it is not there yet.

    The zip and the unpacked folder are temporary entries of <root> (same file system), renamed to
    <root>/<name> only when complete and verified, so an aborted or failed download leaves nothing
    half-done behind. If another job finishes the same model meanwhile, its folder is used.
    """
    final = root / name
    if final.is_dir():
        return final
    model = models[name]
    root.mkdir(parents=True, exist_ok=True)
    tmp_zip = root / f".{name}.{os.getpid()}.zip.part"
    tmp_dir = root / f".{name}.{os.getpid()}.unpack"
    try:
        print(f"Downloading model {name} from {model.url}", file=sys.stderr, flush=True)
        md5 = hashlib.md5()
        with urllib.request.urlopen(model.url) as response, open(tmp_zip, "wb") as f:
            total, done, last = int(response.headers.get("Content-Length") or 0), 0, [0]
            while chunk := response.read(1 << 20):
                f.write(chunk)
                md5.update(chunk)
                done += len(chunk)
                _progress(done, total, last)
        if sys.stderr.isatty():
            print(file=sys.stderr)
        if md5.hexdigest() != model.md5:
            raise RuntimeError(
                f"download of {name} is corrupt: MD5 {md5.hexdigest()}, expected {model.md5} "
                f"(README.md model zoo). Nothing was kept; try again."
            )
        with zipfile.ZipFile(tmp_zip) as z:
            z.extractall(tmp_dir)
        unpacked = tmp_dir / name
        if not (unpacked / "config.yml").is_file():
            raise RuntimeError(f"{model.url} does not contain {name}/config.yml")
        try:
            os.rename(unpacked, final)
        except OSError:
            if not (final / "config.yml").is_file():  # not another job's finished copy
                raise
        print(f"Model {name} saved to {final}", file=sys.stderr, flush=True)
        return final
    finally:
        tmp_zip.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)
