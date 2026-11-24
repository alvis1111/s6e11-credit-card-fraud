from pathlib import Path
import json

exp = Path(__file__).resolve().parents[1]
source = exp / "source" / "credit-card-fraud-lb-0-9539-shallow-tree-stack.ipynb"
notebook = json.loads(source.read_text(encoding="utf-8"))
parts = []
for index, cell in enumerate(notebook.get("cells", [])):
    text = "".join(cell.get("source", []))
    parts.append(f"\n\n===== CELL {index} {cell.get('cell_type', '')} =====\n{text}")
    for output in cell.get("outputs", []):
        if "text" in output:
            parts.append("\n--- OUTPUT ---\n" + "".join(output["text"]))
        data = output.get("data", {})
        if "text/plain" in data:
            parts.append("\n--- OUTPUT ---\n" + "".join(data["text/plain"]))
(exp / "source" / "notebook_extracted.txt").write_text("".join(parts), encoding="utf-8")
print(f"cells={len(notebook.get('cells', []))}")
