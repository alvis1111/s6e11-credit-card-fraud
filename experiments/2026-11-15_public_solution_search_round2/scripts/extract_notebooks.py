"""Extract code, markdown and text outputs from downloaded Kaggle notebooks."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
for source in sorted((EXP / "sources").glob("*/*.ipynb")):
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
    target = source.with_suffix(".txt")
    target.write_text("".join(parts), encoding="utf-8")
    print(f"{source.parent.name}: cells={len(notebook.get('cells', []))}, text={target.name}")
