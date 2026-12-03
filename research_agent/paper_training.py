"""Contribution-aware training-function evidence, separate from paper convergence."""

import json
import os
from pathlib import Path
import subprocess
from threading import Event, Thread

from .discovery import write_json
from .paper_experiment import digest, latest_progress


def validate_training_spec(spec, sources):
    if not isinstance(spec,dict) or spec.get('kind') not in {'author_function','cross_entropy','bce_logits'}:
        raise ValueError('尚未确认作者训练损失，不能以推理通过代替训练验收。')
    ref=spec.get('evidence',{})
    if len(ref.get('quote','').strip())<12 or ref['quote'] not in sources.get(ref.get('path'),''):
        raise ValueError('训练损失缺少可核对的作者源码引文。')
    indices=spec.get('output_indices')
    if indices is not None and (not isinstance(indices,list) or not indices or any(type(i) is not int for i in indices)):
        raise ValueError('训练监督输出索引无效。')
    if spec['kind']=='author_function' and (spec.get('path') not in sources or not spec.get('name','').isidentifier()):
        raise ValueError('作者损失函数入口尚未确认。')


def check_training_receipt(report, run, source_hashes):
    path=Path(report['training_function_report']).resolve(strict=True)
    if not path.is_relative_to(run.resolve()) or digest(path)!=report['training_function_report_sha256']:
        raise ValueError('训练验收报告归属或哈希不符。')
    evidence=json.loads(path.read_text(encoding='utf-8'))
    required={'author_loss_gradient_update_parity','full_dataset_configuration','native_train_validate',
              'optimizer_resume_64_to_128','changed_checkpoint_weights','new_process_full_test'}
    if (evidence.get('passed') is not True or evidence.get('initialization')!='official_checkpoint'
        or evidence.get('candidate_source_hashes')!=source_hashes or not required<=set(evidence.get('checks',[]))
        or evidence.get('updates')!=128):
        raise ValueError('训练功能证据不满足收录条件。')
    if evidence.get('manifest_sha256') != report.get('official_manifest_sha256'):
        raise ValueError('训练与推理使用了不同的官方协议清单。')
    actions=evidence.get('actions',[])
    if ([a.get('action') for a in actions]!=['check','train','resume','test']
        or any(a.get('state')!='succeeded' for a in actions)
        or actions[1]['result'].get('iteration')!=64 or actions[2]['result'].get('iteration')!=128
        or actions[0]['result'].get('dataset_counts')!=evidence.get('dataset_counts')):
        raise ValueError('原生训练、恢复或完整数据检查证据不完整。')
    return evidence


def training(plan,checkout,candidate,settings,run,parity,emit):
    if parity.get('author_checkpoint_equivalence')!='passed':
        return {'training_function_validation':'pending','training_function_reason':'先完成官方权重效果保持验收。'}
    manifest_path=Path(parity['official_manifest'])
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    sources=json.loads((run/'official-source-evidence.json').read_text(encoding='utf-8'))
    try:
        validate_training_spec(manifest['protocol'].get('training_loss'),sources)
    except ValueError as error:
        return {'training_function_validation':'pending','training_function_reason':str(error)}
    verifier=Path(settings['entry']).resolve().with_name('verify_model_training.py')
    if not verifier.is_file():
        return {'training_function_validation':'pending','training_function_reason':'缺少通用训练功能检查工具。'}
    runtime=Path(settings['runtime']).resolve(strict=True)
    rt=json.loads(runtime.read_text(encoding='utf-8'))
    config=checkout/candidate['directory']/'candidate.py'
    before={n:digest(config.parent/n) for n in candidate['files']}
    verifier_hash=digest(verifier)
    root=run/'training-function'
    command=[rt['python'],'-X','utf8','-B',str(verifier),'--manifest',str(manifest_path),
             '--config',str(config),'--checkout',str(checkout),'--runtime',str(runtime),'--root',str(root),
             '--reference-runner',str(Path(__file__).with_name('official_runner.py'))]
    env=os.environ|rt.get('env',{})|settings['env']
    if rt.get('torch_home'):
        env['TORCH_HOME']=rt['torch_home']
    if emit:
        from .paper_terminal import format_command
        emit('训练功能验收','官方权重起点；完整训练池；64 步保存并恢复到 128 步；完整验证和测试。短程分数不作收敛判断。')
        emit('运行命令',format_command(command),copyable=True)
    done=Event()
    def watch():
        previous=None
        while not done.wait(15):
            logs=sorted((root/'native').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)
            progress=latest_progress(logs[0]) if logs else None
            if progress and progress!=previous:
                emit('训练功能验收进度',progress)
                previous=progress
    monitor=Thread(target=watch,daemon=True) if emit else None
    if monitor: monitor.start()
    try:
        completed=subprocess.run(command,cwd=checkout,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    finally:
        done.set()
        if monitor: monitor.join()
    (run/'training-function.log').write_text(completed.stdout+completed.stderr,encoding='utf-8')
    path=root/'acceptance.json'
    if completed.returncode or not path.is_file():
        return {'training_function_validation':'failed','training_function_reason':f'训练功能验收未通过，日志：{run / "training-function.log"}'}
    if before!={n:digest(config.parent/n) for n in candidate['files']} or verifier_hash!=digest(verifier):
        raise ValueError('训练验收期间候选源码或检查工具变化。')
    result={'training_function_validation':'passed','training_function_report':str(path),
            'training_function_report_sha256':digest(path),'training_verifier_sha256':verifier_hash}
    check_training_receipt(result | {'official_manifest_sha256':parity['official_manifest_sha256']},run,before)
    if emit: emit('训练功能验收通过',f'损失/梯度/更新对比、64→128 步恢复、完整验证与测试完成。\n{path}',style='green')
    return result
