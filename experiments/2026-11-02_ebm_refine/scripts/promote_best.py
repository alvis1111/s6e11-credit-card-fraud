"""Promote only the exact candidate whose public score the user confirmed."""
import json
import shutil
import sys
from pathlib import Path
from run import PROJECT,HERE,sha

OUT=HERE.parents[1]/'outputs/ebm_refine'
STAGE=HERE/'best_update'
RECORD=Path('experiments/2026-11-02_high_bin_ebm/submission_record.json')
EXPECTED='cbe19a3910462393e73999ab224e5ff00f4081152b8e0b93546b1d131106ef8f'

def prepare():
    source=PROJECT/'submissions/submission_candidate_oof_0.948475.csv'
    assert sha(source)==EXPECTED
    OUT.mkdir(parents=True,exist_ok=True)
    STAGE.mkdir(parents=True,exist_ok=True)
    for rel in ['submission.csv','submissions/submission_best_0.94866.csv']:
        dest=STAGE/rel; dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
    shutil.copy2(source,OUT/'submission_best_0.94866.csv')
    feedback=json.loads((HERE/'user_feedback.json').read_text(encoding='utf-8'))
    feedback['submission_sha256']=EXPECTED
    (STAGE/RECORD).parent.mkdir(parents=True,exist_ok=True)
    (STAGE/RECORD).write_text(json.dumps(feedback,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'public_best_record.json').write_text(json.dumps(feedback,indent=2,ensure_ascii=False),encoding='utf-8')
    original=(PROJECT/'README.md').read_text(encoding='utf-8')
    a,b=original.index('## 当前最好成绩'),original.index('## 进展轨迹')
    section='''## 当前最好成绩

| 指标 | 值 |
|---|---|
| 公共榜 | **0.94866**（2026-11-02 用户回报；提交编号未提供） |
| 相对上一版公共榜 | **+0.00073**（上一版 0.94793） |
| 五折 OOF AUC | **0.948475204** |
| 当前提交 | `submission.csv` = `submissions/submission_best_0.94866.csv` |
| 配方 | 35% XGBoost depth-2 / max_bin=4096 + 35% LightGBM leaves=4 / max_bin=2047 + 30% EBM（2 袋、2,500 轮、10 交互） |

代码、模型及预测位于 `experiments/2026-11-02_high_bin_ebm/`。公共榜回报对应原候选 `submission_candidate_oof_0.948475.csv`；五折 OOF 与公共榜分数分别记录。

'''
    updated=original[:a]+section+original[b:]
    row='| **depth-2 三种子平均** | **0.947735** | **0.94793** |'
    if '| **高分箱双模型 + EBM** |' not in updated:
        updated=updated.replace(row,row+'\n| **高分箱双模型 + EBM** | **0.948475** | **0.94866** |')
    updated=updated.replace('## 复现当前最佳','## 复现历史 0.94793 版本')
    updated=updated.replace('## 高分箱与 EBM 候选（未提交）','## 高分箱与 EBM 方案（公共榜 0.94866）')
    updated=updated.replace('submission_best_0.94793.csv           当前最佳','submission_best_0.94793.csv           历史最佳\n  submission_best_0.94866.csv           当前公共榜最佳')
    updated=updated.replace('待提交文件：`submissions/submission_candidate_round3.csv`。 当前最佳 `submission.csv` 与公共榜 0.94793 的归档保持不变。','当时的待提交文件：`submissions/submission_candidate_round3.csv`。该轮为历史候选，公共榜 0.94793 的最佳归档仍保留。')
    updated=updated.replace('公共榜 0.94793 对应的根目录 `submission.csv` 保持不变。','该候选已由用户确认公共榜 **0.94866**，现已设为根目录 `submission.csv`。原 0.94793 最佳文件仍保留。')
    (STAGE/'README.md').write_text(updated,encoding='utf-8')
    files=[dict(path=p.relative_to(STAGE).as_posix(),sha256=sha(p)) for p in STAGE.rglob('*') if p.is_file()]
    m=dict(readme_before=sha(PROJECT/'README.md'),submission_before=sha(PROJECT/'submission.csv'),files=files)
    (HERE/'best_manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    print(json.dumps(m,indent=2))

def deploy():
    m=json.loads((HERE/'best_manifest.json').read_text())
    assert sha(PROJECT/'README.md')==m['readme_before']
    assert sha(PROJECT/'submission.csv')==m['submission_before']
    assert sha(PROJECT/'submissions/submission_best_0.94793.csv')=='e3ed4f5d83103c4c00ab80fbe8133a055c1223af62a2acfa16710bd0766198b5'
    for item in m['files']:
        dst=(PROJECT/item['path']).resolve()
        assert dst.is_relative_to(PROJECT.resolve())
        assert sha(STAGE/item['path'])==item['sha256']
        if dst.exists() and item['path'] not in ['README.md','submission.csv']:
            assert sha(dst)==item['sha256'],'Refuse to overwrite a different existing file.'
    for item in sorted(m['files'],key=lambda x:x['path']=='README.md'):
        dst=PROJECT/item['path']; dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(STAGE/item['path'],dst)
        assert sha(dst)==item['sha256']
    assert sha(PROJECT/'submission.csv')==EXPECTED
    receipt=dict(public_best=0.94866,source='user reported',submission_sha256=EXPECTED,previous_best_preserved=True,files=len(m['files']))
    (OUT/'best_archive_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    prepare() if sys.argv[1]=='prepare' else deploy()
