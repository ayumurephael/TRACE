"""TRACE training/inference contracts, shared parameters, masked views and strict exports."""
from dataclasses import asdict,replace

import pytest
import torch
import torch.nn.functional as F

from shifted_attention.config import TraceConfig, SlotACERConfig, config_from_checkpoint
from shifted_attention.evaluation.inference import Predictor
from shifted_attention.model import SRSAACER


def sample():
    generator=torch.Generator().manual_seed(817)
    b,t,n=3,43,4
    x=torch.randn((b,t,n),generator=generator,dtype=torch.float64)
    observed=torch.rand((b,t,n),generator=generator)>.25
    observed[0,8:16]=False
    observed[0,:,3]=False
    observed[1,20]=False
    observed[2]=False
    rows=torch.ones(b,t,dtype=torch.bool)
    rows[1,40:]=False
    channels=torch.ones(b,n,dtype=torch.bool)
    channels[1,3]=False
    timestamp=(1e10+torch.arange(t,dtype=torch.float64)).repeat(b,1)
    x=x.masked_fill(~(observed & rows[:,:,None] & channels[:,None,:]),torch.nan)
    return x,observed,timestamp,channels,rows


def tiny():
    torch.manual_seed(813)
    return SRSAACER(replace(TraceConfig.fixture(),checkpoint_blocks=False,checkpoint_decoder=False)).double()


def assertgrad(named, name, used):
    g=named[name].grad
    if used:
        assert g is not None and torch.isfinite(g).all() and g.norm()>1e-11,name
    else:
        assert g is None or torch.isfinite(g).all() and g.count_nonzero()==0,name


def test_three_losses_update_exactly_the_specified_paths_and_add():
    m=tiny().train()
    args=sample()
    x,obs=args[:2]
    selected=torch.zeros((3,4,6),dtype=torch.bool)
    selected[0,1,2]=True
    selected[1,0,3]=True
    out=m(*args,reconstruction_mask=selected)
    y=(torch.arange(x.shape[1])%3==0).expand(3,-1)
    am=out['anomaly_valid']
    ad=F.binary_cross_entropy_with_logits(out['anomaly_logits'][am],y[am].double())
    # Explicit window-SUM ZLPR (known healthy row, positive + negative row, all-empty row).
    z=out['root_logits']
    zeros=z.new_zeros(1)
    rca=(torch.logsumexp(torch.cat((zeros,z[0,out['root_valid'][0]])),0)
         + torch.logsumexp(torch.cat((zeros,-z[1,:1])),0)
         + torch.logsumexp(torch.cat((zeros,z[1,1:3])),0))/2
    denom=obs[0,16:24,1].sum()+obs[1,24:32,0].sum()
    recon=out["reconstruction_sse"]/denom
    keys={"tokenizer.skip.weight":(1,1,1), "unpatch.weight":(1,1,1),
          "point_pool.seeds":(1,1,0),"point_compress.skip.weight":(1,1,0),
          "point_score.0.weight":(1,1,0),"point_score.1.weight":(1,0,0),
          "evidence_compress.skip.weight":(0,1,0),"acer_gate.weight":(0,1,0),
          "gru_cell.weight_ih":(0,1,0),"gru_cell.weight_hh":(0,1,0),
          "gru_norm.weight":(0,1,0),"root_score.1.weight":(0,1,0),
          "mask_embedding":(0,0,1),"reconstructor.0.weight":(0,0,1)}
    named=dict(m.named_parameters())
    summed={}
    for idx,loss in enumerate((ad,rca,recon)):
        m.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        for name,path in keys.items():
            assertgrad(named,name,path[idx])
        for name,p in named.items():
            if p.grad is not None:
                summed[name]=summed.get(name,0)+p.grad.detach().clone()
    m.zero_grad(set_to_none=True)
    (ad+rca+recon).backward()
    for name,p in named.items():
        if name not in summed:
            assert p.grad is None,name
        else:
            torch.testing.assert_close(p.grad,summed[name],rtol=1e-8,atol=1e-10,msg=name)


def test_damaged_view_only_decodes_selected_tokens_and_never_sees_their_values():
    m=tiny().eval()
    x,obs,t,c,r=sample()
    selected=torch.zeros(3,4,6,dtype=torch.bool)
    selected[0,1,2]=True
    projections=[]
    handle=m.unpatch.register_forward_hook(lambda mod,args,out:projections.append(out))
    try:
        a=m(x,obs,t,c,r,selected,reconstruction_only=True)["reconstruction_sse"]
        xnew=x.clone()
        xnew[0,16:24,1]+=13
        b=m(xnew,obs,t,c,r,selected,reconstruction_only=True)["reconstruction_sse"]
    finally:
        handle.remove()
    assert len(projections)==2
    for projected in projections:assert projected.shape==(1,8*m.config.final_width)
    torch.testing.assert_close(*projections)
    reconstructed=m.reconstructor(projections[0].reshape(1,8,-1)).reshape(8)
    ok=obs[0,16:24,1]
    for result,values in ((a,x),(b,xnew)):
        torch.testing.assert_close(result,(reconstructed[ok]-values[0,16:24,1][ok]).square().sum())
    m.zero_grad(set_to_none=True)
    zero=m(x,obs,t,c,r,torch.zeros_like(selected),reconstruction_only=True)["reconstruction_sse"]
    assert zero==0
    zero.backward()
    for p in (m.mask_embedding,m.unpatch.weight,m.reconstructor[-1].bias):
        assert p.grad is not None and p.grad.count_nonzero()==0


def test_modes_order_padding_and_empty_windows():
    m=tiny().eval()
    x,o,t,c,r=sample()
    both=m(x,o,t,c,r)
    assert torch.equal(both['anomaly_valid'],(r[:,:,None]&c[:,None,:]&o).any(-1))
    assert torch.equal(both['root_valid'],(r[:,:,None]&c[:,None,:]&o).any(1))
    assert not both['anomaly_logits'][~both['anomaly_valid']].count_nonzero()
    assert not both['root_logits'][~both['root_valid']].count_nonzero()
    adi=m(x,o,t,c,r,tasks="tsad")
    root=m(x,o,t,c,r,tasks="rca")
    assert set(adi)=={'anomaly_logits','anomaly_valid'}
    assert set(root)=={'root_logits','root_valid'}
    for key,v in {**adi,**root}.items():
        torch.testing.assert_close(v,both[key])
    perm=[1,3,2,0]
    reordered=m(x[:,:,perm],o[:,:,perm],t,c[:,perm],r)
    torch.testing.assert_close(reordered['anomaly_logits'],both['anomaly_logits'])
    torch.testing.assert_close(reordered['root_logits'],both['root_logits'][:,perm])
    padded=m(F.pad(x,(0,2,0,21),value=torch.nan),F.pad(o,(0,2,0,21)),
             F.pad(t,(0,21),value=torch.nan),F.pad(c,(0,2)),F.pad(r,(0,21)))
    torch.testing.assert_close(padded['anomaly_logits'][:,:x.shape[1]],both['anomaly_logits'])
    torch.testing.assert_close(padded['root_logits'][:,:x.shape[2]],both['root_logits'])


def test_points_are_actually_skipped_in_task_specific_branches():
    m=tiny().eval()
    calls={name:0 for name in ['point_pool','evidence_compress','acer_k','point_score.1']}
    def watch(key):
        def on_call(module,args,out):
            calls[key]+=1
        return on_call
    handles=[m.get_submodule(name).register_forward_hook(watch(name)) for name in calls]
    try:
        m(*sample(),tasks='tsad')
        assert calls['point_pool']>0 and calls['point_score.1']>0
        assert calls['evidence_compress']==calls['acer_k']==0
        for key in calls:calls[key]=0
        m(*sample(),tasks='rca')
        assert calls['point_pool']>0 and calls['evidence_compress']>0
        assert calls['acer_k']==1 and calls['point_score.1']==0
    finally:
        for h in handles:h.remove()


def test_ledger_gru_decay_configuration_and_export():
    with torch.device("meta"):
        full=SRSAACER(TraceConfig())
    assert full.config.stream_width==256 and full.config.final_width==512
    assert sum(p.numel() for p in full.parameters())==32_397_899
    assert sum(p.numel() for p in full.evidence_compress.parameters())==4_466_176
    assert sum(p.numel() for m in (full.gru_cell,full.gru_norm) for p in m.parameters())==1_576_960
    decay,nod=full.decay_parameter_groups(.05)
    ids=lambda group:{id(p) for p in group['params']}
    assert decay['weight_decay']==.05 and nod['weight_decay']==0.
    assert not ids(decay).intersection(ids(nod))
    assert ids(decay)|ids(nod)=={id(p) for p in full.parameters()}
    assert {id(full.gru_cell.weight_ih),id(full.gru_cell.weight_hh)} <= ids(decay)
    assert {id(full.gru_cell.bias_ih),id(full.gru_cell.bias_hh),id(full.gru_norm.weight),id(full.gru_norm.bias)}<=ids(nod)
    shared=full.unpatch
    full.remove_reconstruction_head()
    assert shared is full.unpatch and sum(p.numel() for p in full.parameters())==31_871_818
    assert not hasattr(full,'mask_embedding') and not hasattr(full,'reconstructor')


@pytest.mark.parametrize('exported',[False,True])
def test_strict_checkpoint_predictor_and_history(tmp_path,exported):
    m=tiny().float().eval()
    if exported:m.remove_reconstruction_head()
    weights=asdict(m.config)
    assert type(config_from_checkpoint(weights)) is TraceConfig
    for key in ('architecture_id','evidence_mode','acer_iterations','update_mode','gru_hidden_size','gru_bias','gru_init','decoder_version'):
        with pytest.raises(ValueError):config_from_checkpoint({k:v for k,v in weights.items() if k!=key})
    old=asdict(SlotACERConfig.fixture())
    assert type(config_from_checkpoint(old)) is SlotACERConfig
    legacy=SRSAACER(SlotACERConfig.fixture())
    with pytest.raises(RuntimeError):legacy.load_state_dict(m.state_dict(),strict=True)
    p=tmp_path/'trace.pt'
    torch.save(dict(model_config=weights,model=m.state_dict()),p)
    pred=Predictor(p,'cpu')
    assert pred.model.config.is_trace
    x,*args=sample()
    for kind in ('tsad','rca','both'):
        expected=m(x.float(),*args,tasks=kind)
        actual=pred.model(x.float(),*args,tasks=kind)
        for key in expected:torch.testing.assert_close(actual[key],expected[key])
