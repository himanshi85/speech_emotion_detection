"""Reconcile static thesis index labels against the actual rendered PDF.

Run with the bundled document runtime. Index labels and report page-count
metadata are patched; unrelated parts retain their original bytes. Render
again after a patch, then use --check before the final visual review.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from lxml import etree
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1] / "artifacts/thesis/report-build-20261120"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal(text, *, folded=True):
    value = "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())
    return value.casefold() if folded else value


def contains_title(lines, title, *, folded=True):
    target = normal(title, folded=folded)
    for start in range(len(lines)):
        for length in (1, 2, 3, 4):
            if normal(" ".join(lines[start : start + length]), folded=folded) == target:
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--docx", type=Path, default=ROOT / "VoxNadi_MTech_Thesis.docx")
    parser.add_argument("--navigation", type=Path, default=ROOT / "navigation.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    document = json.loads(args.navigation.read_text())
    reader = PdfReader(args.pdf)
    lines = [
        [line.strip() for line in page.extract_text().splitlines() if line.strip()]
        for page in reader.pages
    ]
    body = next(
        (
            i
            for i, ls in enumerate(lines)
            if contains_title(ls, "CHAPTER 1 INTRODUCTION", folded=False)
        ),
        None,
    )
    if body is None:
        raise ValueError("Cannot identify the first Arabic-numbered body page")
    expected = {}
    records = []
    for entry in document["entries"]:
        matches = [
            i
            for i, ls in enumerate(lines)
            if i >= body and contains_title(ls, entry["title"])
        ]
        if not matches:
            raise ValueError("No rendered target for " + entry["title"])
        if len(matches) > 1 and entry["title"] != "References":
            raise ValueError("Ambiguous rendered target for " + entry["title"])
        actual = matches[0] - body + 1
        expected[entry["anchor"]] = str(actual)
        records.append(
            {**entry, "actual_page_label": str(actual), "pdf_page": matches[0] + 1}
        )
    with ZipFile(args.docx) as archive:
        source = archive.read("word/document.xml")
        tree = etree.fromstring(source)
        seen = {}
        for link in tree.iter(W + "hyperlink"):
            target = link.get(W + "anchor")
            if target not in expected:
                continue
            sibling = link.getnext()
            if sibling is None:
                raise ValueError("Missing index label run")
            values = list(sibling.iter(W + "t"))
            if len(values) != 1:
                raise ValueError("Unexpected index label structure")
            old = values[0].text or ""
            if sibling.find(W + "tab") is None:
                raise ValueError("Index label is missing its tab alignment")
            wanted = expected[target]
            if args.check and old != wanted:
                raise ValueError(
                    f"Index label differs for {target}: {old!r} vs {wanted!r}"
                )
            if not args.check:
                values[0].text = wanted
            seen[target] = seen.get(target, 0) + 1
        if set(seen) != set(expected) or any(count != 1 for count in seen.values()):
            raise ValueError("Index links are missing or duplicated")
        if not args.check:
            target = BytesIO()
            patched = etree.tostring(
                tree, encoding="UTF-8", xml_declaration=True, standalone=True
            )
            with ZipFile(target, "w") as result:
                for part in archive.infolist():
                    value = archive.read(part.filename)
                    if part.filename == "docProps/app.xml":
                        properties = etree.fromstring(value)
                        pages = properties.find(
                            "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages"
                        )
                        if pages is not None:
                            pages.text = str(len(reader.pages))
                        value = etree.tostring(
                            properties,
                            encoding="UTF-8",
                            xml_declaration=True,
                            standalone=True,
                        )
                    result.writestr(
                        part,
                        (patched if part.filename == "word/document.xml" else value),
                    )
        else:
            properties = etree.fromstring(archive.read("docProps/app.xml"))
            pages = properties.find(
                "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages"
            )
            if pages is not None and pages.text != str(len(reader.pages)):
                raise ValueError("DOCX page count differs from the final render")
    if not args.check:
        args.docx.write_bytes(target.getvalue())
    receipt = {
        "mode": "verified_after_render" if args.check else "patched_rerender_required",
        "pdf_pages": len(reader.pages),
        "body_first_pdf_page": body + 1,
        "entries": records,
        "docx_sha256": digest(args.docx),
        "rendered_pdf_sha256": digest(args.pdf),
    }
    name = (
        "navigation_verified.json" if args.check else "navigation_reconciliation.json"
    )
    (args.navigation.parent / name).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"{receipt['mode']}: {len(records)} entries across {len(reader.pages)} PDF pages"
    )


if __name__ == "__main__":
    main()
