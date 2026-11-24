"""Prepare a reviewable archive, then deploy only after filesystem permission."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from datetime import datetime, timezone

from run import PROJECT, HERE, sha

OUT=HERE.parents[1]/'outputs/ebm_refine'
STAGE=HERE/'project_update'
REL=Path('experiments/2026-11-02_ebm_refine')

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

def prepare():
    v=json.loads((OUT/'validation.json').read_text())
    base=v['models'][0]['auc']; auc=v['models'][2]['auc']
    selection=v['selection']
    variant=selection['variant']
    fold_lines='\n'.join(f"| {f} | {v['models'][0]['fold_'+f]:.9f} | {v['models'][2]['fold_'+f]:.9f} | {delta:+.9f} |" for f,delta in v['fold_deltas'].items())
    recipe='70% 高分箱双模型 + 30% 新 EBM' if selection['recipe']=='replace' else '70% 高分箱双模型 + 15% 旧 EBM + 15% 新 EBM'
    report=f'''# EBM 训练预算复核

本轮五折 OOF 从 **{base:.9f}** 变为 **{auc:.9f}**，差值 **{v['delta_auc']:+.9f}**，{v['improved_folds']}/5 折改善。出文件规则通过：**{v['selected']}**。本轮候选公共榜未知；用户已确认上一候选公共榜为 **{v['current_public_best']:.5f}**。

## 改动与选择

旧 EBM 为 2 个袋模型、最多 2,500 轮，五折的两个袋模型均达到主效应训练上限（24 个项 × 2,500 轮 = 60,000 步）。本轮选定 `{variant}`：4 个袋模型、最多 8,000 轮，早停耐心从 50 增至 100。10 个交互、学习率 0.02、最小叶样本 20、L2=1 保持不变。最终固定配方：**{recipe}**。

训练前写入 `protocol.json`；第 0 折筛选，之后把模型和配方写入 `selection.json`，再跑第 1–4 折。整个过程没有根据剩余四折继续调权重。预定要求：总体提升至少 0.00003，排除筛选折后提升为正，至少四折改善。

## 五折验证

| 折 | 上一候选 | 本轮候选 | 差值 |
|---|---:|---:|---:|
{fold_lines}

排除筛选折后，合并 AUC 差值 **{v['confirmation_delta']:+.9f}**。配对 AUC 差值的近似 95% 区间为 {v['paired_auc']['interval_95']}。该区间只描述预测对样本的统计不确定性，不包含反复调参和训练折重叠的影响。

## 校验与限制

- 仅使用原始 24 列，排除 ID；EBM 内部验证、分箱及交互选择只使用外层训练折。
- 固定 StratifiedKFold(5, shuffle=True, random_state=42)，验证预测每行覆盖一次。
- 五个保存模型各重新加载并预测前 1,000 行测试集，与保存预测一致。
- 提交文件已校验：299,984 行、唯一 ID、与测试/模板顺序一致、有限的 [0,1] 概率及 SHA-256。
- 历史多轮已反复使用相同五折，因此不能把本轮提升当作独立留出集上的无偏结果。最终泛化提升仍需公共榜及未参与调参的数据确认。
- 根目录 submission.csv 更新为用户已确认公共榜 0.94866 的上一候选。本轮新候选单独保存，所有历史最佳均保留。
- protocol.json 与 runs/manifest.json 为训练开始时的快照，彼时尚未收到 0.94866 公共榜回报；最新成绩另存于 user_feedback.json 和 validation.json。

## 复现

安装 `scripts/requirements.txt`，在项目根目录运行：

```powershell
python experiments/2026-11-02_ebm_refine/scripts/run.py --project . --output experiments/2026-11-02_ebm_refine/runs --variant {variant} --folds 0 1 2 3 4
python experiments/2026-11-02_ebm_refine/scripts/evaluate.py --project . --runs experiments/2026-11-02_ebm_refine/runs --output experiments/2026-11-02_ebm_refine/results
```

训练复现依赖项目数据和上一轮 `2026-11-02_high_bin_ebm/results` 的两份预测；其校验值在 manifest 中。仅重新评估本轮结果时使用归档的 runs/reference.npz 即可。Windows 沙箱可能缺失 PROCESSOR_ARCHITECTURE，脚本在确认 win-amd64 后补足该进程变量。

方法参考：[InterpretML EBM 参数文档](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html)。本轮配置由已有模型达到训练上限的证据提出，未套用无法核实的排行榜方案。
'''
    (OUT/'experiment_report.md').write_text(report,encoding='utf-8')
    for name in ['run.py','evaluate.py','package.py','promote_best.py','progress.py','requirements.txt','protocol.json','selection.json','user_feedback.json']:
        copy(HERE/name,STAGE/REL/'scripts'/name)
    copy(HERE.parent/'paired_auc.py',STAGE/REL/'scripts/paired_auc.py')
    for p in (HERE/'runs').iterdir():
        if p.is_file(): copy(p,STAGE/REL/'runs'/p.name)
    for p in HERE.glob('*.log'): copy(p,STAGE/REL/'logs'/p.name)
    copy(HERE/'previous_iterations.json',STAGE/REL/'results/previous_iterations.json')
    copy(HERE/'user_feedback.json',STAGE/REL/'provenance/user_feedback.json')
    for name in ['experiment_report.md','metrics.csv','validation.json','predictions.npz']:
        copy(OUT/name,STAGE/REL/'results'/name)
    copy(OUT/'experiment_report.md',STAGE/REL/'README.md')
    candidate_name=f'submission_candidate_ebm_refine_{auc:.6f}.csv'
    if v['selected']:
        copy(OUT/'submission_candidate.csv',STAGE/REL/'results/submission_candidate.csv')
        copy(OUT/'submission_candidate.csv',STAGE/'submissions'/candidate_name)
    record=dict(public_score=None,oof_auc=auc,selected=v['selected'],submission=v.get('submission'),recipe=recipe)
    (STAGE/REL/'submission_record.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    old_readme=(PROJECT/'README.md').read_text(encoding='utf-8')
    updated_readme=old_readme.replace('## 高分箱与 EBM 候选（未提交）','## 高分箱与 EBM 方案（公共榜 0.94866）')
    feedback=json.loads((HERE/'user_feedback.json').read_text(encoding='utf-8'))
    feedback['submission_sha256']=sha(PROJECT/'submissions/submission_candidate_oof_0.948475.csv')
    previous_record=STAGE/'experiments/2026-11-02_high_bin_ebm/submission_record.json'
    previous_record.parent.mkdir(parents=True,exist_ok=True)
    previous_record.write_text(json.dumps(feedback,indent=2,ensure_ascii=False),encoding='utf-8')
    best_source=PROJECT/'submissions/submission_candidate_oof_0.948475.csv'
    assert sha(best_source)=='cbe19a3910462393e73999ab224e5ff00f4081152b8e0b93546b1d131106ef8f'
    copy(best_source,STAGE/'submission.csv')
    copy(best_source,STAGE/'submissions/submission_best_0.94866.csv')
    copy(best_source,OUT/'submission_best_0.94866.csv')
    (OUT/'public_best_record.json').write_text(json.dumps(feedback,indent=2,ensure_ascii=False),encoding='utf-8')
    start=updated_readme.index('## 当前最好成绩')
    end=updated_readme.index('## 进展轨迹')
    current='''## 当前最好成绩

| 指标 | 值 |
|---|---|
| 公共榜 | **0.94866**（2026-11-02 用户回报；提交编号未提供） |
| 相对上一版公共榜 | **+0.00073**（上一版 0.94793） |
| 五折 OOF AUC | **0.948475204** |
| 当前提交 | `submission.csv` = `submissions/submission_best_0.94866.csv` |
| 配方 | 35% XGBoost depth-2 / max_bin=4096 + 35% LightGBM leaves=4 / max_bin=2047 + 30% EBM（2 袋、2,500 轮、10 交互） |

代码、模型及预测位于 `experiments/2026-11-02_high_bin_ebm/`。公共榜回报对应原候选 `submission_candidate_oof_0.948475.csv`；五折 OOF 与公共榜分数分别记录。

'''
    updated_readme=updated_readme[:start]+current+updated_readme[end:]
    old_row='| **depth-2 三种子平均** | **0.947735** | **0.94793** |'
    if '| **高分箱双模型 + EBM** |' not in updated_readme:
        updated_readme=updated_readme.replace(old_row,old_row+'\n| **高分箱双模型 + EBM** | **0.948475** | **0.94866** |')
    updated_readme=updated_readme.replace('## 复现当前最佳','## 复现历史 0.94793 版本')
    updated_readme=updated_readme.replace('较当前 0.94793 版本的 OOF','较当时 0.94793 版本的 OOF')
    updated_readme=updated_readme.replace('submission_best_0.94793.csv           当前最佳','submission_best_0.94793.csv           历史最佳\n  submission_best_0.94866.csv           当前公共榜最佳')
    updated_readme=updated_readme.replace('待提交文件：`submissions/submission_candidate_round3.csv`。 当前最佳 `submission.csv` 与公共榜 0.94793 的归档保持不变。','当时的待提交文件：`submissions/submission_candidate_round3.csv`。该轮为历史候选，公共榜 0.94793 的最佳归档仍保留。')
    updated_readme=updated_readme.replace('公共榜 0.94793 对应的根目录 `submission.csv` 保持不变。','该候选已由用户确认公共榜 **0.94866**，现已设为根目录 `submission.csv`。原 0.94793 最佳文件仍保留。')
    addition=f'\n\n## EBM 增加训练量复核（公共榜待验证）\n\n实验目录：`{REL.as_posix()}/`。五折 OOF 从 {base:.9f} 变为 **{auc:.9f}**，差值 {v["delta_auc"]:+.9f}，{v["improved_folds"]}/5 折改善。固定配方：{recipe}。\n\n'
    addition+=f'候选：`submissions/{candidate_name}`。\n' if v['selected'] else '未通过预设出文件条件，未生成新的提交候选。\n'
    addition+='本轮候选公共榜分数未知；根目录 `submission.csv` 对应已确认公共榜 0.94866 的上一版。详见实验目录的报告与校验记录。\n'
    (STAGE/'README.md').write_text(updated_readme.rstrip()+addition,encoding='utf-8')
    copy(PROJECT/'README.md',STAGE/REL/'provenance/README_before.md')
    files=[dict(path=p.relative_to(STAGE).as_posix(),sha256=sha(p),size=p.stat().st_size) for p in sorted(STAGE.rglob('*')) if p.is_file()]
    manifest=dict(target=str(PROJECT),readme_before_sha256=sha(PROJECT/'README.md'),best_before_sha256=sha(PROJECT/'submission.csv'),best_after_sha256=sha(best_source),files=files)
    (HERE/'archive_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    bundle=OUT/'reproducible_bundle.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for item in files:
            if item['path'].startswith(REL.as_posix()+'/'):
                z.write(STAGE/item['path'],item['path'])
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
    print(json.dumps(dict(files=len(files),bundle_bytes=bundle.stat().st_size,selected=v['selected'],auc=auc),indent=2))

def deploy():
    m=json.loads((HERE/'archive_manifest.json').read_text())
    root=Path(m['target']).resolve()
    assert root==PROJECT.resolve()
    assert sha(root/'README.md')==m['readme_before_sha256'],'README changed: re-stage.'
    assert sha(root/'submission.csv')==m['best_before_sha256'],'Public-best file changed.'
    for item in m['files']:
        source=STAGE/item['path']; target=(root/item['path']).resolve()
        assert target.is_relative_to(root) and target!=root
        assert sha(source)==item['sha256']
        if target.exists() and item['path'] not in ['README.md','submission.csv']:
            assert sha(target)==item['sha256'],f'Existing different file: {target}'
    for item in sorted(m['files'],key=lambda q:q['path']=='README.md'):
        copy(STAGE/item['path'],root/item['path'])
        assert sha(root/item['path'])==item['sha256']
    assert sha(root/'submission.csv')==m['best_after_sha256']
    receipt=dict(archived_files=len(m['files']),target=str(root),experiment=REL.as_posix(),public_best_updated_to=0.94866,new_unsubmitted_candidate_kept_separate=True,utc=datetime.now(timezone.utc).isoformat())
    (OUT/'archive_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','deploy'])
    args=parser.parse_args()
    prepare() if args.action=='prepare' else deploy()
