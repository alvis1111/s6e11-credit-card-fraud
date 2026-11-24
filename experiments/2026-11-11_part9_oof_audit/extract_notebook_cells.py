import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = {
    "part12": ROOT / "sources" / "part12" / "s6e11-part-12-wide-stack-2nd-lm-lb-0-95298.ipynb",
    "lm_ladder": ROOT / "sources" / "lm_ladder" / "s6e11-lm-ladder-part-1-own-lm-step-lb-0-95346.ipynb",
}
TERMS = ("part9", "part 9", "testbag", "gb_testbag", "gbn_w", "lm7_", "oof", "strike")

for label, path in NOTEBOOKS.items():
    notebook = json.loads(path.read_text(encoding="utf-8"))
    blocks = []
    for index, cell in enumerate(notebook.get("cells", [])):
        source = "".join(cell.get("source", []))
        if any(term in source.lower() for term in TERMS):
            blocks.append(
                f"===== CELL {index} ({cell.get('cell_type', 'unknown')}) =====\n{source}\n"
            )
    output = ROOT / "sources" / f"{label}_relevant_cells.txt"
    output.write_text("\n".join(blocks), encoding="utf-8")
    print(f"{label}: {len(blocks)} relevant cells -> {output}")
