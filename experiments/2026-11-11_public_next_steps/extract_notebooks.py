import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for path in sorted((ROOT / "sources").glob("*/*.ipynb")):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    blocks = []
    for index, cell in enumerate(notebook.get("cells", [])):
        source = "".join(cell.get("source", []))
        blocks.append(f"===== CELL {index} ({cell.get('cell_type', 'unknown')}) =====\n{source}\n")
    output = path.with_suffix(".txt")
    output.write_text("\n".join(blocks), encoding="utf-8")
    print(f"{path.parent.name}: {len(blocks)} cells, {output.stat().st_size} bytes")
