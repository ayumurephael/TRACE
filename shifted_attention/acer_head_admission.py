"""Validate BF16 full diagnostic readout incl. signed lag / G1 / PMA VJP on the actual GPU.

torchrun --standalone --nproc_per_node=6 -m shifted_attention.acer_head_admission --output DIR
Writes an independent receipt per rank; intentionally no inter-rank collectives for this test.
"""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from .acer_slot import slot_attention
from .config import SlotACERConfig, TraceConfig
from .model import SRSAACER


def check(device, seed):
    torch.manual_seed(seed)
    # Deterministic public fixture, no training data. The head still uses full production D/H.
    cfg=replace(SlotACERConfig(),blocks=1,acer_channel_tile=2,acer_query_tile=11)
    m=SRSAACER(cfg).to(device).eval()
    with torch.no_grad():m.acer_lag.normal_(std=.15)
    H=torch.randn(2,3,37,512,device=device,requires_grad=True)
    mask=torch.rand(2,3,37,device=device)>.15
    mask[1]=False
    mask[0,:,7]=False
    m0=mask.any(1); y=torch.randn(2,3,device=device)
    aweight=torch.randn(2,37,8,device=device)
    params={n:p for n,p in m.named_parameters() if n.startswith(('acer_','evidence_','point_affine','root_score'))}
    def run(backend):
        def read(*args, **kwargs):
            kwargs["backend"] = backend
            return slot_attention(*args, **kwargs)
        with patch('shifted_attention.acer_slot.slot_attention',side_effect=read) as dispatched:
            with torch.autocast('cuda',torch.bfloat16):
                e=m.evidence(H,mask,False)
                z,ok=m.root_from_evidence(H,e,mask)
                a=m.point_affine(e)
                loss=(a*aweight*m0[...,None]).sum()*.05+(y*z*ok).sum()
            grads=torch.autograd.grad(loss,(H,*params.values()))
        if not dispatched.called:
            raise RuntimeError('head bypassed the selected slot kernel')
        return dict(root_logits=z.detach(),point_logits=a.detach(),evidence=e.detach(),
                    **dict(zip(('H',*params.keys()),grads)))
    torch.backends.cuda.matmul.allow_tf32=False
    ref=run('dense')
    cand=run('triton')
    errors={}; fail=[]
    for n,t in ref.items():
        da=(t-cand[n]).float()
        absmax=da.abs().max().item(); rn=t.float().norm().item()
        rel=da.norm().item()/max(rn,1e-6)
        ok=(torch.isfinite(da).all().item() and ((absmax<=1e-5) if rn<1e-6 else (rel<=.02)))
        errors[n]=dict(relative_l2=rel,max_abs=absmax,reference_norm=rn,passed=ok)
        if n=="evidence_pool.attention.k_proj.bias":
            # This parameter is a softmax gauge, so BOTH gradients must be exactly
            # zero, not just close to one another after quantized cancellation.
            both_zero=(t.count_nonzero().item()==0 and cand[n].count_nonzero().item()==0)
            ok=ok and both_zero
            errors[n].update(passed=ok,analytically_zero_both=both_zero)
        if not ok:fail.append(n)
    return dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,device=str(device),gpu=torch.cuda.get_device_name(device),torch=str(torch.__version__),
                seed=seed,shape=list(H.shape),autocast='bf16',cases='shared-KV, 17 bins, empty sample, partial source, absolute query offsets',
                errors=errors,failed=fail,passed=not fail)


def trace_comparison(reference_run, actual_run):
    # Unit-scale outputs; VJP probes are normalized by the number of valid
    # slots/points. Use the same fixed abs/relative criterion for every tensor.
    reference, ref_bias_work = reference_run
    actual, actual_bias_work = actual_run
    errors={}
    for name,ref in reference.items():
        delta=(actual[name].float()-ref.float()).double()
        norm=ref.double().norm().item()
        rel=delta.norm().item()/max(norm,1e-12)
        absolute=delta.abs().max().item()
        passed=(rel<=.02 or absolute<=1e-5)
        entry=dict(reference_norm=norm,relative_l2=rel,max_abs=absolute)
        if name == "point_pool.attention.k_proj.bias":
            # A shared additive bias sums the row adjoints. Measure cancellation
            # relative to their L1 contraction, before their signs cancel.
            # Two BF16 roundoffs (one per compared path) give 2 * 2^-8.
            bound=(2**-7)*torch.maximum(ref_bias_work[name],actual_bias_work[name])
            near_zero=(ref.abs()<=bound) & (actual[name].abs()<=bound)
            close=(delta.abs()<=1e-5) | (near_zero & (delta.abs()<=bound))
            entry['max_cancellation_bound']=bound.max().item()
            entry['roundoff_only_pass']=not passed and close.all().item()
            passed=passed or close.all().item()
        errors[name]=dict(**entry,passed=bool(torch.isfinite(delta).all()) and passed)
    return errors


def check_trace(device,seed,precision):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=replace(TraceConfig(),blocks=1,acer_query_tile=11,acer_channel_tile=2,gru_precision="fp32")
    model=SRSAACER(cfg).to(device).eval()
    with torch.no_grad():
        model.acer_lag.normal_(std=.15)
        # Exercise the ordered nonlinear correction, in addition to its linear skip.
        model.evidence_compress.correction.weight.normal_(std=.01)
    H=torch.randn(2,3,37,512,device=device,requires_grad=True)
    obs=torch.rand(2,3,37*8,device=device)>.35
    obs[0,:,7*8:8*8]=False
    obs[0,:,11]=False
    obs[0,1,17*8:18*8]=False
    obs[0,:,-3:]=False
    obs[1]=False
    valid=obs.unflatten(-1,(-1,8)).any(-1)
    names=('unpatch.','point_pool.','point_compress.','point_score.','evidence_compress.',
           'acer_','gru_','root_score.')
    params={n:p for n,p in model.named_parameters() if n.startswith(names)}
    score_probe=torch.randn(2,37*8,device=device)/obs.any(1).sum()
    root_probe=torch.randn(2,3,device=device)/valid.any(-1).sum()
    def run(backend,mode):
        model.config=replace(cfg,acer_backend=backend,gru_precision=mode)
        bias_work={}
        def record(name):
            def observe(module,inputs,out):
                def accumulate(grad):
                    mag=grad.detach().abs().reshape(-1,grad.shape[-1]).sum(0)
                    bias_work[name]=bias_work.get(name,0.)+mag
                out.register_hook(accumulate)
            return observe
        handles=[model.point_pool.attention.k_proj.register_forward_hook(
            record("point_pool.attention.k_proj.bias"))]
        try:
            with torch.autocast('cuda',torch.bfloat16):
                scores,e=model.point_evidence(H,obs)
                roots,ok,blocks=model.root_from_evidence(H,e,valid,return_blocks=True)
                loss=(scores*score_probe).sum()+(roots*root_probe).sum()
            gradients=torch.autograd.grad(loss,(H,e,*params.values()))
        finally:
            for handle in handles:handle.remove()
        if (not torch.equal(ok,valid.any(-1)) or
                any(row.count_nonzero().item() for row in
                    (scores[~obs.any(1)],e[~valid.any(1)],blocks[~valid],
                     gradients[0][~valid],gradients[1][~valid.any(1)]))):
            raise AssertionError("empty TRACE row contributes an output or VJP")
        return (dict(points=scores.detach(),evidence=e.detach(),roots=roots.detach(),
                     blocks=blocks.detach(),**dict(zip(('dH','dE',*params.keys()),gradients))),
                bias_work)
    ref=run('dense','fp32')
    baseline=run('triton','fp32')
    sections={"dense_vs_triton_fp32_gru":trace_comparison(ref,baseline)}
    if precision!="fp32":
        mixed=run('triton',precision)
        sections['fp32_vs_mixed_gru_cross_round_vjp']=trace_comparison(baseline,mixed)
        sections['dense_fp32_vs_production']=trace_comparison(ref,mixed)
    # In FP64, check the unmodified point attention itself (no gauge-fixed projection).
    model.double()
    scores,e=model.point_evidence(H[:,:,:3].double(), obs[:,:,:24])
    gauge_grad,=torch.autograd.grad((scores*score_probe[:,:24]).sum()+e.square().mean(),
                                    model.point_pool.attention.k_proj.bias)
    fp64_max=gauge_grad.abs().max().item()
    failed=[group+'/'+name for group,errors in sections.items() for name,r in errors.items() if not r['passed']]
    if not fp64_max <= 1.e-12:failed.append('fp64_point_key_bias')
    return dict(architecture_id=cfg.architecture_id,normalization_mode=cfg.normalization_mode,
                gru_precision=precision,device=str(device),gpu=torch.cuda.get_device_name(device),
                torch=str(torch.__version__),shape=list(H.shape),seed=seed,backend='triton',
                tolerance=dict(relative_l2=.02,absolute_max=1e-5,
                               point_key_bias_only="both near zero and difference bounded coordinatewise by 2^-7 times row-adjoint L1, abs floor 1e-5",
                               rule="relative L2 or absolute max or cancellation test; all finite"),
                fp64_point_key_bias_abs=fp64_max,fp64_point_key_bias_limit=1e-12,
                comparisons=sections,failed=failed,passed=not failed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--architecture-id',choices=(SlotACERConfig.expected_architecture,TraceConfig.expected_architecture),
                   default=SlotACERConfig.expected_architecture)
    p.add_argument('--gru-precision',choices=('fp32','bf16_matmul_fp32_state'),default='fp32')
    args=p.parse_args()
    rank=int(os.environ.get('LOCAL_RANK','0'));device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    args.output.mkdir(parents=True,exist_ok=True)
    result=(check_trace(device,17000+rank,args.gru_precision)
            if args.architecture_id==TraceConfig.expected_architecture else check(device,17000+rank))
    out=args.output/f'head-bf16-rank-{rank}.json'
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(out,result['passed'],result['failed'],flush=True)
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
