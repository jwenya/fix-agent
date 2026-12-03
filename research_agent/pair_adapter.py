"""Adapt an author's paired-image logits network using native Open-CD segmentation."""

import ast
import hashlib
import json
from pathlib import Path
import re

from .discovery import write_json
from .selector_adapter import modules


def generate_pair(plan: dict, checkout: Path, attempt: Path, slug: str, *, emit=None) -> dict | None:
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    sources=json.loads((attempt/"source-excerpts.json").read_text(encoding="utf-8"))
    candidates={}
    for path,source in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            tree=ast.parse(source)
        except SyntaxError:
            continue
        for cls in tree.body:
            if not isinstance(cls,ast.ClassDef):
                continue
            forward=next((m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name=="forward"),None)
            if forward and len(forward.args.args)==3:
                candidates[path+"@"+cls.name]=ast.get_source_segment(source,forward)[-2200:]
    if not candidates:
        return None
    cfg=get_config_from_spec("mini.yaml").get("model",{})
    prompt="""Select only the COMPLETE paper model whose forward takes two RGB images, constructor works with no arguments,
and directly returns logits for binary change. Exclude subblocks and baselines. Return JSON key (exact path@class, or null
if unavailable), output_index (null for a tensor, otherwise integer index of the principal prediction according to the author test code),
channels (1 or 2). Optionally include mean and std arrays of six finite numbers in 0..255 pixel units (first RGB then second RGB), taken from author's inference preprocessing, otherwise null. changed_logit_bias is the explicit bias added to the change logit ONLY during two-channel inference, otherwise 0. Include a short output_evidence exact quote from the author's evaluation or training code where the prediction index is consumed; do not quote the forward definition if available. Return null key if probability/logit interpretation or principal output is unclear."""
    cues={p:t[:18000] for p,t in sources.items() if Path(p).stem.lower() in {"test","train","cal_acc","data_loader","cd_dataset","data_utils","trainer","evaluator","main_cd","eval_cd","networks"}}
    response=completion(model=get_model_name(config=cfg),messages=[{"role":"system","content":prompt},
        {"role":"user","content":json.dumps({"paper":plan["paper"],"source_plan":plan["mechanism"],"available":candidates,"entry_points":cues})}],
        **(cfg.get("model_kwargs",{})|{"temperature":0,"timeout":120,"response_format":{"type":"json_object"}}))
    choice=json.loads(response.choices[0].message.content)
    if choice.get("key") not in candidates:
        return None
    path,cls=choice["key"].split("@")
    if emit:
        emit("候选起草 · 定位模型", f"{path} → {cls}")
    index,channels=choice["output_index"],choice["channels"]
    if (index is not None and type(index) is not int) or channels not in (1,2):
        raise ValueError("Invalid output binding")
    files=modules({"class_path":path,"class_name":cls,"dataset_path":path,"dataset_class":cls},plan,sources)
    receipts={}
    for name,source in list(files.items()):
        before=hashlib.sha256(source.encode()).hexdigest()
        source=source.replace("from torchvision.models.utils import load_state_dict_from_url","from torch.hub import load_state_dict_from_url")
        lines=source.splitlines(keepends=True)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node,ast.keyword) and node.arg=="pretrained" and isinstance(node.value,ast.Constant) and node.value.value is True:
                line=node.value.lineno-1
                start,end=node.value.col_offset,node.value.end_col_offset
                if lines[line][start:end]=="True":
                    lines[line]=lines[line][:start]+"(__import__('os').environ.get('OPENCD_ENGINEERING_INIT') != 'random')"+lines[line][end:]
        files[name]="".join(lines)
        receipts[name]={"author_path":next(p for p,t in sources.items() if Path(p).name==name and hashlib.sha256(t.encode()).hexdigest()==before),"author_commit":plan["commit"],"original_sha256":before,"compatible_sha256":hashlib.sha256(files[name].encode()).hexdigest()}
    from math import isfinite
    normalization = {}
    mean,std = choice.get("mean"),choice.get("std")
    if all(isinstance(row,list) and len(row)==6 and all(type(x) in {float,int} and isfinite(x) for x in row) for row in (mean,std)) and min(std)>0:
        factor=255 if max(std)<=1 and max(mean)<=1 else 1
        normalization={"mean":[x*factor for x in mean],"std":[x*factor for x in std]}
        choice["opencd_normalization"]=normalization
    bias=choice.get("changed_logit_bias",0) or 0
    if type(bias) not in (float,int) or not isfinite(bias):
        raise ValueError("Invalid inference bias")
    train_source="\n".join(text for path,text in sources.items() if Path(path).stem.lower()=="train")
    supervised=sorted({int(n) for n in re.findall(r"criterion\(\s*\w+\[(\d+)\]\s*,",train_source)}) if index is not None else []
    choice["supervised_output_indices"]=supervised
    folder="projects/"+re.sub(r"[^a-zA-Z0-9_]","_",slug)
    package=folder.replace("/",".")
    files["__init__.py"]=""
    files["backbone.py"]=f"""from torch import nn
from opencd.registry import MODELS
from opencd.models.decode_heads.identity_head import IdentityHead
from .{Path(path).stem} import {cls}


@MODELS.register_module()
class PublishedPairNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = {cls}()

    def forward(self, first, second):
        outputs = self.network(first, second)
        logits = {('outputs' if index is None else 'outputs['+str(index)+']')}
        if logits.ndim != 4 or logits.shape[1] != {channels}:
            raise ValueError('Unexpected author prediction shape')
        if not self.training and {channels} == 2 and {bias!r}:
            logits = logits.clone()
            logits[:, 1] += {bias!r}
        if not self.training or not {supervised!r}:
            return (logits,)
        return tuple(outputs[i] for i in {supervised!r})


@MODELS.register_module()
class PublishedHead(IdentityHead):
    def loss(self, inputs, batch_data_samples, train_cfg):
        losses = {{}}
        for index, logits in enumerate(inputs):
            values = self.loss_by_feat(logits, batch_data_samples)
            losses.update({{f'output_{{index}}.{{key}}':value for key,value in values.items()}})
        return losses
"""
    base="""_base_ = ['../../configs/_base_/models/fc_siam_diff.py',
          '../../configs/common/standard_256x256_40k_levircd.py']
data_root = '{{$OPENCD_DATA_ROOT:data/LEVIR-CD}}'
test_pipeline = [dict(type='MultiImgLoadImageFromFile'),dict(type='MultiImgLoadAnnotations'),dict(type='MultiImgPackSegInputs')]
train_dataloader = dict(batch_size=2,num_workers=0,persistent_workers=False,
    sampler=dict(_delete_=True,type='DefaultSampler',shuffle=True),dataset=dict(data_root=data_root))
val_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,dataset=dict(data_root=data_root,pipeline=test_pipeline))
test_dataloader = dict(batch_size=1,num_workers=0,persistent_workers=False,dataset=dict(data_root=data_root,pipeline=test_pipeline))
train_cfg = dict(_delete_=True,type='EpochBasedTrainLoop',max_epochs=1,val_interval=1)
param_scheduler = []
default_hooks = dict(checkpoint=dict(by_epoch=True,interval=1),logger=dict(interval=50,log_metric_by_epoch=True))
randomness = dict(seed=42,deterministic=False)
"""
    base += "model = dict(data_preprocessor=" + repr(normalization) + ")\n" if normalization else ""
    files["control.py"]=base
    files["candidate.py"]=base.split("model = dict(data_preprocessor=")[0]+f"""custom_imports = dict(imports=['{package}.backbone'],allow_failed_imports=False)
model = dict(data_preprocessor={normalization!r}, backbone=dict(_delete_=True,type='PublishedPairNetwork'),
             decode_head=dict(_delete_=True,type='PublishedHead',in_channels={channels},in_index=0,
                              num_classes=2,out_channels={channels},align_corners=False,threshold=0.5,
                              loss_decode=dict(type='mmseg.CrossEntropyLoss',use_sigmoid={channels==1!r})))
"""
    dest=checkout/folder
    dest.mkdir(parents=True,exist_ok=False)
    for name,src in files.items():
        compile(src,name,"exec")
        (dest/name).write_text(src,encoding="utf-8")
        if emit:
            emit("候选起草 · 已写入文件", dest / name)
    manifest={"directory":folder,"files":sorted(files),"pair_binding":choice,"adapter_digest":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"source_receipts":receipts,
              "mechanism":plan["mechanism"],"limitations":"Default model acceptance: same official checkpoint and equivalent inputs for pinned author and native Open-CD inference on the complete test split. Default acceptance also requires source-evidenced loss/gradient/update parity and short native training from official weights, save/resume and complete validation/test; short metrics do not establish convergence. The generated one-epoch training configuration is an engineering template, not the paper reproduction protocol. Missing official-weight evidence blocks collection; full training requires an explicit user request.",
              "source_hashes":{n:hashlib.sha256((dest/n).read_bytes()).hexdigest() for n in files}}
    write_json(attempt/"candidate.json",manifest)
    write_json(attempt/"source-excerpts.json",sources)
    return manifest
