#!/usr/bin/env python3
"""Repo-owned structural Mermaid gate (Issue #1088).

Check top-level Markdown fences for unclosed/empty blocks, unknown diagram
keywords and bare semicolons in sequence messages. This is not a full parser.
Run: python3 scripts/check_mermaid.py [root-dir]
"""

import os
import re
import sys

DIAGRAM_TYPES = {
    "architecture-beta", "block-beta", "C4Component", "C4Container", "C4Context",
    "C4Deployment", "C4Dynamic", "classDiagram", "classDiagram-v2", "erDiagram",
    "flowchart", "flowchart-elk", "gantt", "gitGraph", "graph", "journey",
    "kanban", "mindmap", "packet-beta", "pie", "quadrantChart", "radar-beta",
    "requirementDiagram", "sankey-beta", "sequenceDiagram", "stateDiagram",
    "stateDiagram-v2", "timeline", "treemap-beta", "xychart-beta", "zenuml",
}
DIRECTORY_SKIP_LIST = {".git", "node_modules", "target"}
# Preserve JavaScript's whitespace and ASCII entity semantics across the port.
WHITESPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)
SPACE = "[" + WHITESPACE + "]"
FENCE_RE = re.compile(r"^(" + SPACE + r"*)(`{3,}|~{3,})([^\r\n\u2028\u2029]*)$")
ENTITY_RE = re.compile(r"&(?:#[0-9]+|#x[0-9a-fA-F]+|[a-zA-Z0-9_]+);")


def diagram_type_of(body):
    """First token of the first non-blank body line."""
    header = next((line.strip(WHITESPACE) for line in body if line.strip(WHITESPACE)), "")
    return re.split("[" + WHITESPACE + "{]", header)[0]


def extract_mermaid_blocks(file, source):
    """Extract top-level Mermaid fences, retaining one-based opening lines."""
    blocks = []
    marker = None
    is_mermaid = False
    body = []
    fence_line = 0
    for index, line in enumerate(source.split("\n")):
        match = FENCE_RE.fullmatch(line)
        if marker is None:
            if match:
                marker = match[2]
                is_mermaid = match[3].strip(WHITESPACE).lower() == "mermaid"
                fence_line = index + 1
                body = []
            continue
        closes = (match is not None and match[2][0] == marker[0]
                  and len(match[2]) >= len(marker) and not match[3].strip(WHITESPACE))
        if not closes:
            if is_mermaid:
                body.append(line)
            continue
        if is_mermaid:
            blocks.append(dict(file=file, fenceLine=fence_line,
                               diagramType=diagram_type_of(body), lines=body, unclosed=False))
        marker = None
        is_mermaid = False
    if marker is not None and is_mermaid:
        blocks.append(dict(file=file, fenceLine=fence_line,
                           diagramType=diagram_type_of(body), lines=body, unclosed=True))
    return blocks


def validate_block(block):
    """Return findings in the original validation precedence and body order."""
    base = {key: block[key] for key in ("file", "fenceLine", "diagramType")}

    def finding(line, message, offender=""):
        return dict(base, blockLine=line, message=message, offendingLine=offender)

    if block["unclosed"]:
        return [finding(0, "mermaid block opened here is never closed by a matching fence.")]
    kind = block["diagramType"]
    if not kind:
        return [finding(0, "mermaid block is empty — remove it or add a diagram.")]
    if kind not in DIAGRAM_TYPES:
        offender = next(line.strip(WHITESPACE) for line in block["lines"] if line.strip(WHITESPACE))
        return [finding(1, f"unknown Mermaid diagram type '{kind}' — the block will not render.", offender)]
    if kind != "sequenceDiagram":
        return []
    findings = []
    for index, line in enumerate(block["lines"]):
        colon = line.find(":")
        if colon == -1 or ";" not in ENTITY_RE.sub("", line[colon + 1:]):
            continue
        findings.append(finding(
            index + 1,
            "message text contains unescaped ';' which Mermaid parses as a "
            "statement separator. Replace ';' with ',' or ' — ' (or remove it).",
            line.strip(WHITESPACE),
        ))
    return findings


def check_markdown(file, source):
    """Validate every Mermaid block in one Markdown source."""
    return [finding for block in extract_mermaid_blocks(file, source)
            for finding in validate_block(block)]


def format_finding(finding):
    """Render the existing file:line diagnostic verbatim."""
    where = f"Line {finding['blockLine']}: " if finding["blockLine"] > 0 else ""
    offender = f" Offending line: {finding['offendingLine']}" if finding["offendingLine"] else ""
    return (f"[mermaid] {finding['file']}:{finding['fenceLine']} "
            f"({finding['diagramType'] or 'unknown'}): {where}{finding['message']}{offender}")


def collect_markdown_files(root):
    """Walk Markdown files, excluding the same directories and symlinks as Deno."""
    found = []
    with os.scandir(root) as entries:
        for entry in entries:
            path = root.removesuffix("/") + "/" + entry.name
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in DIRECTORY_SKIP_LIST:
                    found.extend(collect_markdown_files(path))
            elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".md"):
                found.append(path)
    return sorted(found, key=lambda path: path.encode("utf-16-be", errors="surrogatepass"))


def check_tree(root):
    """Scan the tree, preserving newline characters in file contents."""
    findings = []
    for file in collect_markdown_files(root):
        with open(file, encoding="utf-8-sig", errors="replace", newline="") as source:
            findings.extend(check_markdown(file, source.read()))
    return findings


def main():
    findings = check_tree(sys.argv[1] if len(sys.argv) > 1 else ".")
    for finding in findings:
        print(format_finding(finding), file=sys.stderr)
    if findings:
        print(f"check-mermaid: FAILED — {len(findings)} Mermaid problem(s) found.", file=sys.stderr)
        return 1
    print("check-mermaid: all Mermaid blocks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
