"""Emit both runtimes from the same frozen coefficients."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import TYPE_CHECKING

from drowse.base.atomic import write_bytes_atomic, write_json_atomic
from . import features

if TYPE_CHECKING:
    from .distill import CompileReport

_JS = r"""
function* codeLines(lines) {
  let quote = "";
  for (const line of lines) {
    let clean = "", i = 0;
    while (i < line.length) {
      const c = line[i];
      if (quote) {
        if (c === "\\") {
          i += 2;
          continue;
        }
        if (line.startsWith(quote, i)) {
          i += quote.length;
          quote = "";
          continue;
        }
      } else if (c === "#") {
        break;
      } else if (c === "'" || c === '"') {
        quote = line.startsWith(c.repeat(3), i) ? c.repeat(3) : c;
        clean += " ";
        i += quote.length;
        continue;
      } else {
        clean += c;
      }
      i++;
    }
    if (quote.length === 1) quote = "";
    yield clean.replace(/\t/g, "    ");
  }
}

function features(text, domain) {
  const words = text.match(/[a-zA-Z_][a-zA-Z_0-9]*/g) || [];
  const counts = new Map();
  for (const w of words) {
    const k = w.toLowerCase();
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  const count = group => group.split(" ").reduce((s, w) => s + (counts.get(w) || 0), 0);
  const freq = c => text.split(c).length - 1;
  const n = words.length, lines = text.split("\n");
  const row = {chars: [...text].length, words:n, unique:counts.size, lines:lines.length};
  if (domain === "prose") {
    Object.assign(row, {
      hedges:count("may might could probably possibly maybe perhaps apparently likely uncertain seems"),
      certainty:count("always never certainly clearly definitely absolutely must"),
      negation:count("no not neither nor without"),
      questions:freq("?"), exclamations:freq("!"), commas:freq(","), periods:freq("."),
      diversity:counts.size / Math.max(1,n),
      entropy:-[...counts.values()].reduce((s,v) => s + v/n * Math.log2(v/n),0)
    });
  } else if (domain === "trace") {
    Object.assign(row, {
      turns:count("user assistant system observation"),
      errors:count("error failed failure traceback exception timeout"),
      retries:count("retry retries again retrying attempt"),
      tools:count("tool tool_call tool_calls function_call action command"),
      successes:count("ok passed success done"),
      repeated_lines:lines.length - new Set(lines).size
    });
  } else if (domain === "code") {
    const nodes = [], suites = [], names = new Set();
    let depth=0, branches=0, loops=0, exceptions=0, returns=0, functions=0, nested_returns=0;
    for (const clean of codeLines(lines)) {
      const tokens = clean.match(/[a-zA-Z_][a-zA-Z_0-9]*/g);
      if (!tokens) continue;
      for (const t of tokens) names.add(t);
      const indent = clean.match(/^ */)[0].length;
      while (suites.length && suites.at(-1)[0] >= indent) suites.pop();
      const kind = tokens[0] === "async" && tokens.length > 1 ? tokens[1] : tokens[0];
      nodes.push([kind, suites.at(-1)?.[1] ?? -1]);
      branches += ["if","elif","case"].includes(kind);
      loops += ["while","for"].includes(kind);
      exceptions += ["try","except","finally","raise"].includes(kind);
      functions += kind === "def";
      returns += kind === "return";
      nested_returns += kind === "return" && suites.some(([,j]) => ["if","elif","else"].includes(nodes[j][0]));
      if (clean.replace(/[ \r]+$/,"").endsWith(":")) {
        suites.push([indent,nodes.length-1]);
        depth = Math.max(depth,suites.length);
      }
    }
    const empty_handlers = nodes.filter(([kind,parent]) =>
      kind === "pass" && parent >= 0 && nodes[parent][0] === "except").length;
    Object.assign(row, {statements:nodes.length,empty_handlers,depth,branches,loops,exceptions,returns,functions,nested_returns,
                        identifiers:names.size,underscores:freq("_")});
  }
  return row;
}
export function score(text) {
  const row = features(text, rule.domain);
  return rule.bias + Object.entries(rule.weights).reduce((s,[k,v]) => s + row[k]*v,0);
}
export default score;
"""


def sources(report: CompileReport) -> dict[str, str]:
    """Return standalone scanner.py and scanner.mjs sources for Tier 1.

    ``inspect.getsource(features)`` embeds the Python module and requires
    features.py on disk. Keep the separate ``_JS`` implementation in sync
    manually whenever the Python scanner changes.
    """
    rule = json.dumps(dict(domain=report.domain, bias=report.tier1.bias, weights=report.tier1.weights), allow_nan=False)
    python = (
        inspect.getsource(features)
        + f"\nRULE = {rule}\n"
        + """
def score(text):
    return linear(features(text, RULE["domain"]), RULE["bias"], RULE["weights"])


if __name__ == "__main__":
    import sys
    sys.stdout.write(str(score(sys.stdin.read())) + "\\n")
"""
    )
    return {"scanner.py": python, "scanner.mjs": f"const rule = {rule};\n" + _JS}


def emit(report: CompileReport, out_dir: str | Path) -> None:
    """Write both Tier 1 scanners and the full guard.json report to out_dir.

    Emission is independent of the holdout verdict. Check ``tier1_saturated``
    before relying on the exported rule.
    """
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    for name, code in sources(report).items():
        write_bytes_atomic(path / name, code.encode())
    write_json_atomic(path / "guard.json", report.to_dict())
