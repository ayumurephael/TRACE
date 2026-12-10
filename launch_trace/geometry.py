"""Qualify six asymmetric H100 memory envelopes and the complete immutable 30k sampler."""
import argparse
from collections import Counter
from datetime import timedelta
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from shifted_attention.config import TraceConfig
from shifted_attention.data import Corpus, atomic_json
from shifted_attention.model import SRSAACER
from shifted_attention.train import RankIndices, execution_config
from shifted_attention.view_schedule import make_plan

# Test each width actually supported, at each memory/activation-policy boundary.
WIDTHS=(1,4,8,16,32,64,128)
LENGTHS=(256,512,1024,2048,4096,8192)

def safe_bounds(rows, kind):
    good={(x["t"],x["n"]):x[kind]["ok"] for x in rows}
    # An accepted envelope must also cover every tested smaller shape inside its rectangle.
    corners=[(t,n) for t in LENGTHS for n in WIDTHS
             if all(good[u,k] for u in LENGTHS for k in WIDTHS if u<=t and k<=n)]
    return [[t,n] for t,n in corners if not any((u>t or k>n) and u>=t and k>=n for u,k in corners)]

def qualify_schedule(table,cfg,cards):
    budget=30000*24
    source=RankIndices(table,17,budget,0,0,6,4,balance=True,config=cfg,microbatch=1,view_policy={"cards":cards})
    digest=hashlib.sha256()
    histogram=Counter()
    start=time.monotonic()
    for _,(ordinal,block) in zip(range(30000),source.blocks()):
        try: phase,groups=make_plan(table,block,cfg,cards)
        except RuntimeError as exc:
            shapes=[(int(r["t"]),int(r["n"])) for r in table[block]]
            raise RuntimeError(f"No complete six-rank placement at step {ordinal//24+1}, shapes={shapes}") from exc
        histogram[phase]+=1
        jobs=[job for group in groups for job in group]
        for kinds in (("joint","clean"),("joint","masked")):
            assert sorted(i for i,k in jobs if k in kinds)==list(range(24))
        digest.update(np.asarray(block,dtype="<u4").tobytes())
    return dict(updates=sum(histogram.values()),windows=budget,seed=17,canonical_sha256=digest.hexdigest(),
                phases=histogram,seconds=time.monotonic()-start)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--gru-precision",required=True)
    args=parser.parse_args()
    if args.policy.exists():raise FileExistsError(args.policy)
    rank=int(os.environ["LOCAL_RANK"]); device=torch.device("cuda",rank)
    torch.cuda.set_device(device);dist.init_process_group("nccl",device_id=device,timeout=timedelta(hours=2))
    prop=torch.cuda.get_device_properties(device)
    if dist.get_world_size()!=6 or 'H100' not in prop.name:raise RuntimeError("Need six H100 GPUs")
    uuid="GPU-"+str(prop.uuid).lower().removeprefix("gpu-")
    sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    free,total=torch.cuda.mem_get_info(device)
    cap=int((free/2**20-768)//1024)
    if cap<3:raise RuntimeError(f"insufficient free memory on rank {rank}: {free//2**20} MiB")
    torch.cuda.set_per_process_memory_fraction(cap*2**30/total,device)
    extra=20 if cap>=40 else 12 if cap>=24 else 6 if cap>=14 else 2 if cap>=5 else 0
    torch.manual_seed(17)
    cfg=execution_config(TraceConfig(gru_precision=args.gru_precision),"adaptive-lag-v1")
    model=SRSAACER(cfg,activation_extra_gib=extra,execution_profile="adaptive-lag-v1").to(device)
    net=DDP(model,device_ids=[rank],broadcast_buffers=False)
    opt=torch.optim.AdamW(model.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95))
    def probe(module,t,n,what):
        x=torch.randn(1,t,n,device=device)
        obs=torch.ones_like(x,dtype=torch.bool);row=obs[:,:,0];cv=obs[:,0,:]
        tm=torch.arange(t,device=device,dtype=torch.float64)[None]
        sel=torch.rand(1,n,t//8,device=device)<.15;sel[:,:,0]=False;sel[:,:,-1]=True
        training=what!="eval"
        opt.zero_grad(set_to_none=False)
        model.train(training)
        with torch.set_grad_enabled(training),torch.autocast("cuda",dtype=torch.bfloat16):
            out=module(x,obs,tm,cv,row,reconstruction_mask=sel if what in ("joint","masked") else None,reconstruction_only=what=="masked")
            loss=x.new_zeros(())
            if what!="masked":loss=out["anomaly_logits"].float().mean()+out["root_logits"].float().mean()
            if what in ("joint","masked"):loss=loss+out["reconstruction_sse"]/((8*sel.sum()).clamp_min(1))
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        elif not torch.isfinite(loss):raise FloatingPointError("nonfinite validation output")
        torch.cuda.synchronize(device)
    # Build actual reducer buckets and persistent optimizer/gradient storage. Shape probes
    # use the same module locally: OOM on one physical GPU must not strand peers in NCCL.
    for _ in range(3):probe(net,128,4,"joint")
    def attempt(t,n,kind):
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device);start=time.monotonic()
        try:probe(model,t,n,kind)
        except torch.OutOfMemoryError:ok=False
        else:ok=True
        alloc=torch.cuda.max_memory_allocated(device)/2**20
        reserve=torch.cuda.max_memory_reserved(device)/2**20
        if not ok:
            opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
        return dict(ok=ok,allocated_mib=alloc,reserved_mib=reserve,seconds=time.monotonic()-start)
    rows=[];peaks=[]
    for t in LENGTHS:
        for n in WIDTHS:
            item={"t":t,"n":n}
            item["joint"]=attempt(t,n,"joint")
            for kind in ("clean","masked"):
                if item["joint"]["ok"]:
                    # Simultaneous full dual-view graphs include both separate task graphs.
                    item[kind]=dict(item["joint"],source="covered by complete joint update")
                else:item[kind]=attempt(t,n,kind)
            item["eval"]=attempt(t,n,"eval")
            rows.append(item)
            peaks.extend(curve["reserved_mib"] for curve in [item["joint"],item["masked"],item["clean"],item["eval"]] if curve["ok"])
            atomic_json(args.policy.parent/f"geometry-rank-{rank}.json",dict(uuid=uuid,cap_gib=cap,rows=rows))
    card=dict(device_uuid=uuid,minimum_free_mib=int(max(peaks))+512,
              evidence=f"TRACE dual-view AdamW, DDP allocated buckets, measured {uuid} at {sha}",
              limits={k:safe_bounds(rows,k) for k in ("joint","clean","masked")},evaluation_limits=safe_bounds(rows,"eval"))
    card["fallback_joint_limits"]=card["limits"]["joint"]
    rec=dict(rank=rank,uuid=uuid,cap=cap,extra=extra,free_mib=free/2**20,card=card,rows=rows)
    records=[None]*6
    dist.all_gather_object(records,rec)
    if rank==0:
        cards=[r["card"] for r in records]
        # Eval is only sharded across ranks with measured coverage; no rank truncates its assigned inputs.
        for split in ("validation","test"):
            tab=Corpus(args.dataset/split).table
            for n in np.unique(tab["n"]):
                t=int(np.max(tab["t"][tab["n"]==n]))
                if not any(t<=u and n<=k for c in cards for u,k in c["evaluation_limits"]):
                    raise RuntimeError(f"no evaluation placement for {(t,n)}")
        schedule=qualify_schedule(Corpus(args.dataset/"train").table,cfg,cards)
        atomic_json(args.policy,dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,
                    gru_precision=cfg.gru_precision,sha=sha,cards=cards,allocator_caps_gib=[v["cap"] for v in records],
                    activation_extra_gib=[v["extra"] for v in records],stress=records,schedule=schedule,eval_batch=1))
    dist.barrier();dist.destroy_process_group()
if __name__=="__main__":main()
