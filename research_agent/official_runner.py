"""GPU paired-image parity runner; protocol comes from per-task source evidence."""

import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_author(directory, module_path):
    path = Path(module_path)
    target = (directory/path).resolve()
    if not target.is_relative_to(directory.resolve()) or path.suffix != ".py":
        raise ValueError("Invalid author entry path")
    package = "_official_reference"
    current = directory
    for part in (None, *path.parts[:-1]):
        if part is not None:
            package += "."+part
            current /= part
        namespace = ModuleType(package)
        namespace.__path__ = [str(current)]
        sys.modules[package] = namespace
    return load(package+"."+path.stem,target)


def validate_protocol(spec):
    for field in ("mean", "std"):
        values = spec.get(field)
        if not isinstance(values, list) or len(values) != 6 or any(type(x) not in (int,float) or not math.isfinite(x) for x in values):
            raise ValueError(f"Invalid {field}")
    if any(not 0 <= x <= 1 for x in spec["mean"]) or any(not 0 < x <= 1 for x in spec["std"]):
        raise ValueError("Unsupported normalization")
    if spec.get("channels") not in (1,2) or spec.get("output_kind") not in ("logits", "probabilities"):
        raise ValueError("Unsupported prediction semantics")
    if spec["channels"] == 2 and spec["output_kind"] != "logits":
        raise ValueError("Two-channel probabilities need a separate adapter")
    if spec.get("output_index") is not None and type(spec["output_index"]) is not int:
        raise ValueError("Invalid output index")
    if not isinstance(spec.get("constructor_kwargs"),dict) or not isinstance(spec.get("strip_prefix"),str):
        raise ValueError("Invalid checkpoint/constructor protocol")
    if spec.get("state_dict_key") is not None and not isinstance(spec["state_dict_key"],str):
        raise ValueError("Invalid checkpoint key")
    if type(spec.get("changed_logit_bias")) not in (int,float) or not math.isfinite(spec["changed_logit_bias"]):
        raise ValueError("Invalid output bias")


def scores(values):
    tn, fp, fn, tp = values
    if 2*tp+fp+fn == 0 or tp+fp+fn == 0:
        raise ValueError("Change-class metrics undefined on this test split")
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,changed_f1=2*tp/(2*tp+fp+fn),changed_iou=tp/(tp+fp+fn))


def main(manifest_path, checkout, config_path, runtime_path):
    import numpy as np
    from PIL import Image
    import torch

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    validate_protocol(protocol)
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    torch.set_num_threads(runtime.get("cpu_threads",4))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback forbidden")
    sys.path.extend(runtime.get("shared_dependencies",[]))
    sys.path.insert(0,str(checkout))
    if runtime.get("defer_optional_mmcv_ops"):
        load("experiment_launcher",Path(os.environ["OPENCD_EXPERIMENT_ENTRY"])).deferred_extensions()
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from opencd.registry import DATASETS, MODELS
    import opencd
    import opencd.datasets
    import opencd.models

    if Path(opencd.__file__).resolve().parent != checkout / "opencd":
        raise ValueError("Open-CD imported from a different worktree")
    cfg = Config.fromfile(str(config_path))
    init_default_scope(cfg.default_scope)
    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    data_root = Path(os.environ["OPENCD_DATA_ROOT"]).resolve()
    expected = {p.name for p in (data_root/"test"/"A").glob("*.png")}
    if (not expected or len(dataset) != len(expected) or len(dataset) != manifest["dataset"]["test_pairs"]
        or type(dataset).__name__ != manifest["dataset"]["type"]):
        raise ValueError("Complete prepared test split required")
    seen = set()
    rows = []
    for i in range(len(dataset)):
        row = dataset.get_data_info(i)
        paths = list(map(lambda p:Path(p).resolve(),row["img_path"]))+[Path(row["seg_map_path"]).resolve()]
        name = paths[0].name
        if name in seen or paths != [data_root/"test"/kind/name for kind in ("A","B","label")]:
            raise ValueError("Unexpected test sample mapping")
        seen.add(name)
        rows.append(row)
    if seen != expected:
        raise ValueError("Test subset or duplicate samples detected")
    model = MODELS.build(cfg.model).cuda().eval()
    author_dir = Path(manifest["author_directory"])
    module_path, class_name = manifest["author_model"].split("@")
    sys.path.insert(0,str(author_dir))
    sys.path.insert(0,str((author_dir/module_path).parent))
    author = getattr(load_author(author_dir,module_path),class_name)(**protocol["constructor_kwargs"]).cuda().eval()
    checkpoint = Path(manifest["weight"]["path"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != manifest["weight"]["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    checkpoint_key = None
    if isinstance(state,dict) and state and all(isinstance(v,torch.Tensor) for v in state.values()):
        pass
    elif protocol["state_dict_key"] is not None:
        checkpoint_key = protocol["state_dict_key"]
        state = state[protocol["state_dict_key"]]
    else:
        raise ValueError("Checkpoint is neither a raw tensor state_dict nor the evidenced container")
    prefix = protocol["strip_prefix"]
    if not prefix and all(k.startswith("module.") for k in state):
        prefix = "module."
    converted = {k.removeprefix(prefix):v for k,v in state.items()}
    if len(converted) != len(state):
        raise ValueError("Checkpoint key collision")
    author.load_state_dict(converted,strict=True)
    model.backbone.network.load_state_dict(converted,strict=True)
    totals = torch.zeros((2,4),dtype=torch.int64,device="cuda")
    mean = torch.tensor(protocol["mean"],device="cuda").view(1,6,1,1)
    std = torch.tensor(protocol["std"],device="cuda").view(1,6,1,1)
    pixel_count = disagreements = 0
    max_input = max_logits = 0.0
    data_hash = hashlib.sha256()
    start = time.monotonic()
    with torch.inference_mode():
        for i,row in enumerate(rows):
            arrays=[]
            for path in row["img_path"]:
                data_hash.update(Path(path).read_bytes())
                with Image.open(path) as img:
                    arrays.append(np.array(img.convert("RGB")))
            data_hash.update(Path(row["seg_map_path"]).read_bytes())
            rgb = torch.from_numpy(np.concatenate(arrays,axis=2)).permute(2,0,1).unsqueeze(0).cuda().float()/255
            inputs=(rgb-mean)/std
            outputs=author(inputs[:,:3],inputs[:,3:])
            logits=outputs if protocol["output_index"] is None else outputs[protocol["output_index"]]
            if logits.ndim != 4 or logits.shape[1] != protocol["channels"] or logits.shape[2:] != inputs.shape[2:]:
                raise ValueError("Unexpected author prediction shape")
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite author output")
            if protocol["channels"] == 2:
                logits=logits.clone()
                logits[:,1]+=protocol["changed_logit_bias"]
                prediction=logits.argmax(dim=1)
            else:
                probabilities=logits.sigmoid() if protocol["output_kind"] == "logits" else logits
                if torch.any((probabilities<0)|(probabilities>1)):
                    raise ValueError("Invalid author probability")
                prediction=(probabilities[:,0]>0.5).long()
            batch=model.data_preprocessor(pseudo_collate([dataset[i]]),training=False)
            input_diff=(inputs-batch["inputs"]).abs().max().item()
            max_input=max(max_input,input_diff)
            if input_diff>1e-5:
                raise ValueError("Author and Open-CD preprocessing differ")
            result=model(**batch,mode="predict")[0]
            integrated=result.pred_sem_seg.data.long()
            native_logits=result.seg_logits.data.unsqueeze(0)
            if not torch.isfinite(native_logits).all():
                raise ValueError("Nonfinite Open-CD output")
            if native_logits.shape == logits.shape:
                max_logits=max(max_logits,(native_logits-logits).abs().max().item())
            with Image.open(row["seg_map_path"]) as img:
                gt=torch.from_numpy(np.array(img.convert("L"))).cuda().unsqueeze(0)>=128
            native_gt=result.gt_sem_seg.data
            if not torch.equal(gt,native_gt.bool()) or torch.any((native_gt!=0)&(native_gt!=1)):
                raise ValueError("Test labels differ")
            for side,pred in enumerate((prediction,integrated)):
                if pred.shape != gt.shape or torch.any((pred!=0)&(pred!=1)):
                    raise ValueError("Invalid binary prediction")
                totals[side]+=torch.bincount((gt.long()*2+pred).flatten(),minlength=4)
            pixel_count+=gt.numel()
            disagreements+=(prediction!=integrated).sum().item()
            if (i+1)%128==0 or i+1==len(rows):
                print(f"{i+1}/{len(rows)} test pairs | mask disagreements={disagreements}",flush=True)
    report={"author_commit":manifest["author_commit"],"weight_sha256":manifest["weight"]["sha256"],
            "manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest(),"gpu":torch.cuda.get_device_name(0),
            "config":str(config_path),"test_pairs":len(rows),"test_pixels":pixel_count,
            "test_data_sha256":data_hash.hexdigest(),"checkpoint_keys_loaded_strictly":len(converted),
            "checkpoint_container_key_used":checkpoint_key,"checkpoint_prefix_removed":prefix,
            "mask_disagreement_pixels":disagreements,"max_absolute_normalized_input_difference":max_input,
            "max_absolute_logit_difference":max_logits,"comparison_label_policy":">=128 for both paths",
            "author":scores(totals[0].tolist()),"opencd":scores(totals[1].tolist()),"seconds":time.monotonic()-start}
    output=manifest_path.parent/"official-parity"/"parity-report.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    if os.name == "nt" and not ctypes.windll.kernel32.SetThreadExecutionState(0x80000003):
        raise RuntimeError("Windows awake request failed")
    try:
        main(*(Path(p).resolve() for p in sys.argv[1:]))
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
