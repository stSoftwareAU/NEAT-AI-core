// Temporary test transport for the logic-only port (Issue #1088).
// Retire with the TypeScript tests in the second PR required by #1086.
/** One ```mermaid block located in a Markdown file. */
export interface MermaidBlock {
  /** Path of the Markdown file the block came from. */
  file: string;
  /** 1-based line number of the opening ```mermaid fence. */
  fenceLine: number;
  /** First token of the block's first non-blank line (e.g. "flowchart"). */
  diagramType: string;
  /** Block body, fences excluded. */
  lines: string[];
  /** True when the opening fence is never closed by a matching fence. */
  unclosed: boolean;
}

/** A single Mermaid problem found in a block. */
export interface MermaidFinding {
  file: string;
  /** 1-based line number of the opening fence, for `file:line` diagnostics. */
  fenceLine: number;
  diagramType: string;
  /** 1-based line number *within* the block body (0 when block-level). */
  blockLine: number;
  message: string;
  offendingLine: string;
}

const SCRIPT_DIR = new URL("../scripts/", import.meta.url).pathname;

function callPython<T>(method: string, ...args: unknown[]): T {
  const result = new Deno.Command("python3", {
    args: [
      "-B",
      "-c",
      "import json, sys; sys.path.insert(0, sys.argv[1]); " +
      "import check_mermaid; " +
      "print(json.dumps(getattr(check_mermaid, sys.argv[2])(*json.loads(sys.argv[3]))))",
      SCRIPT_DIR,
      method,
      JSON.stringify(args),
    ],
    stdout: "piped",
    stderr: "piped",
  }).outputSync();
  if (!result.success) {
    throw new Error(new TextDecoder().decode(result.stderr));
  }
  return JSON.parse(new TextDecoder().decode(result.stdout));
}

export function extractMermaidBlocks(
  file: string,
  source: string,
): MermaidBlock[] {
  return callPython("extract_mermaid_blocks", file, source);
}

export function checkMarkdown(file: string, source: string): MermaidFinding[] {
  return callPython("check_markdown", file, source);
}

export function formatFinding(finding: MermaidFinding): string {
  return callPython("format_finding", finding);
}

export function checkTree(root: string): Promise<MermaidFinding[]> {
  return Promise.resolve(callPython("check_tree", root));
}
