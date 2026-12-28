"""Behaviour tests for the repo-owned Mermaid gate (Issues #379, #1088).

Run: python3 -m unittest discover -s tests -p check_mermaid_test.py
The fourteen cases preserve the original TypeScript fixtures and assertions.
"""

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from check_mermaid import (
    check_markdown,
    check_tree,
    extract_mermaid_blocks,
    format_finding,
)


class MermaidTests(unittest.TestCase):
    def test_records_fence_line_and_diagram_type(self):
        source = "\n".join([
            "# Title", "", "```mermaid", "flowchart LR", "    A --> B", "```", "",
        ])
        blocks = extract_mermaid_blocks("doc.md", source)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["fenceLine"], 3)
        self.assertEqual(blocks[0]["diagramType"], "flowchart")
        self.assertEqual(blocks[0]["lines"], ["flowchart LR", "    A --> B"])

    def test_ignores_mermaid_nested_in_wider_fence(self):
        source = "\n".join([
            "Example of how to write one:", "", "````markdown", "```mermaid",
            "flowchart LR", "    A --> B;;", "```", "````",
        ])
        self.assertEqual(extract_mermaid_blocks("doc.md", source), [])

    def test_flags_unescaped_semicolon_in_sequence_message(self):
        source = "\n".join([
            "```mermaid", "sequenceDiagram", "    participant GA as GitHub Actions",
            "    Note over GA: 1 concurrent run; publishers keep every run", "```",
        ])
        findings = check_markdown("doc.md", source)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["diagramType"], "sequenceDiagram")
        self.assertEqual(findings[0]["fenceLine"], 1)
        self.assertEqual(findings[0]["blockLine"], 3)
        self.assertIn("unescaped ';'", findings[0]["message"])
        self.assertIn("Note over GA: 1 concurrent run; publishers keep every run",
                      findings[0]["offendingLine"])

    def test_accepts_sequence_note_with_semicolon_replaced(self):
        source = "\n".join([
            "```mermaid", "sequenceDiagram", "    participant GA as GitHub Actions",
            "    Note over GA: 1 concurrent run — publishers keep every run", "```",
        ])
        self.assertEqual(check_markdown("doc.md", source), [])

    def test_treats_html_entities_as_escaped(self):
        source = "\n".join([
            "```mermaid", "sequenceDiagram", "    Dev->>GA: push tag v&lt;version&gt;", "```",
        ])
        self.assertEqual(check_markdown("doc.md", source), [])

    def test_leaves_semicolons_in_non_sequence_diagrams_alone(self):
        # Mermaid parses ';' inside a quoted flowchart label as literal text.
        source = "\n".join([
            "```mermaid", "flowchart LR",
            '    A["reads env; writes nothing"] --> B', "```",
        ])
        self.assertEqual(check_markdown("doc.md", source), [])

    def test_reports_every_offending_line(self):
        source = "\n".join([
            "```mermaid", "sequenceDiagram", "    A->>B: first; broken",
            "    B->>A: second; broken", "```",
        ])
        findings = check_markdown("doc.md", source)
        self.assertEqual([finding["blockLine"] for finding in findings], [2, 3])

    def test_rejects_empty_mermaid_block(self):
        findings = check_markdown("doc.md", "\n".join(["```mermaid", "", "```"]))
        self.assertEqual(len(findings), 1)
        self.assertIn("empty", findings[0]["message"])

    def test_rejects_unknown_diagram_type(self):
        findings = check_markdown("doc.md", "\n".join([
            "```mermaid", "flowchat LR", "    A --> B", "```",
        ]))
        self.assertEqual(len(findings), 1)
        self.assertIn("unknown Mermaid diagram type", findings[0]["message"])

    def test_fails_loud_on_unclosed_fence(self):
        findings = check_markdown("doc.md", "\n".join([
            "```mermaid", "flowchart LR", "    A --> B",
        ]))
        self.assertEqual(len(findings), 1)
        self.assertIn("never closed", findings[0]["message"])

    def test_accepts_every_diagram_type_used_in_repository(self):
        for header in [
            "flowchart LR", "flowchart TD", "flowchart TB", "graph TD",
            "sequenceDiagram", "classDiagram", "stateDiagram-v2", "gitGraph",
        ]:
            with self.subTest(header=header):
                source = "\n".join(["```mermaid", header, "    A --> B", "```"])
                self.assertEqual(check_markdown("doc.md", source), [], header)

    def test_formats_file_line_diagnostic_with_diagram_type(self):
        finding, = check_markdown("docs/x.md", "\n".join([
            "```mermaid", "sequenceDiagram", "    A->>B: a; b", "```",
        ]))
        text = format_finding(finding)
        self.assertIn("docs/x.md:1", text)
        self.assertIn("(sequenceDiagram)", text)
        self.assertIn("Line 2:", text)

    def test_scans_committed_markdown_without_errors(self):
        findings = check_tree(str(REPO_ROOT))
        self.assertEqual([format_finding(finding) for finding in findings], [],
                         "committed Markdown must have no Mermaid findings")

    def test_surfaces_broken_diagram_written_into_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "bad.md").write_text("\n".join([
                "```mermaid", "sequenceDiagram", "    A->>B: one; two", "```", "",
            ]), encoding="utf-8")
            findings = check_tree(directory)
            self.assertEqual(len(findings), 1)
            self.assertTrue(findings[0]["file"].endswith("bad.md"), findings[0]["file"])


if __name__ == "__main__":
    unittest.main()
