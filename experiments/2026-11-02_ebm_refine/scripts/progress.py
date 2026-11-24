import json
from pathlib import Path

root=Path(__file__).resolve().parent
rows=[]
for path in sorted((root/'runs').glob('long4_fold*.json')):
    r=json.loads(path.read_text())
    rows.append(dict(fold=r['fold'],baseline=r['baseline_auc'],candidate=r['replacement_auc'],
                     delta=r['replacement_auc']-r['baseline_auc'],seconds=round(r['seconds'],1)))
print(json.dumps(rows,indent=2))
