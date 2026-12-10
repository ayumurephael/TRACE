"""Independent FP64 oracles for the TRACE point decoder and competitive, recurrent head."""
import copy
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from shifted_attention.config import ModelConfig, TraceConfig
from shifted_attention.model import SRSA, SRSAACER


def fixture(**kwargs):
    return SRSAACER(replace(TraceConfig.fixture(), **kwargs)).double()


def hidden(model):
    torch.manual_seed(810)
    h = torch.randn(2, 4, 7, model.config.final_width, dtype=torch.float64)
    obs = torch.rand(2, 4, 56) > .26
    obs[0, :, 11] = False
    obs[0, :, 16:24] = False
    obs[0, :, 53:] = False
    obs[0, 3, 0:8] = False
    obs[1] = False
    return h.requires_grad_(), obs


def matches(actual, expected, name="tensor"):
    torch.testing.assert_close(actual, expected, rtol=2e-8, atol=2e-10,
                               msg=lambda reason: name + ": " + reason)


def grads(output, params, signal):
    return torch.autograd.grad(output, params, signal, allow_unused=False)


@pytest.mark.parametrize("masking", ["full", "asynchronous"])
def test_point_logits_input_and_all_parameter_vjps_match_original_srsa(masking):
    torch.manual_seed(810)
    model = fixture().eval()
    old = SRSA(ModelConfig.fixture()).double().eval()
    names = ["unpatch", "point_pool", "point_compress", "point_score"]
    for name in names:
        getattr(old, name).load_state_dict(getattr(model, name).state_dict())
    h, observed = hidden(model)
    if masking == "full":
        observed.fill_(True)
    h_ref = h.detach().clone().requires_grad_()
    actual, evidence = model._point_evidence_chunk(h, observed, need_tsad=True, need_rca=False)
    assert evidence is None
    reference = old._point_chunk(h_ref, observed)
    matches(actual, reference)
    signal = torch.randn_like(reference)
    def leaves(m, encoded):
        return [encoded] + [p for name in names for p in getattr(m, name).parameters()]
    for x, y in zip(grads(actual, leaves(model, h), signal),
                    grads(reference, leaves(old, h_ref), signal)):
        matches(x, y)
    assert not actual[~observed.any(1)].count_nonzero()


def point_evidence_reference(model, h, observed):
    # Unpack one real time at a time; the PMA gets the true observed set of that time.
    b, n, p, d = h.shape
    w = model.config.patch_width
    dense = F.linear(h, model.unpatch.weight, model.unpatch.bias).reshape(b, n, p*w, d)
    points = []
    for t in range(w*p):
        mem = dense[:, :, t]
        pool = model.point_pool(mem, observed[:, :, t])
        point = model.point_score[0](model.point_compress(pool.flatten(1)))
        points.append(torch.where(observed[:, :, t].any(1, keepdim=True), point, 0.))
    fsys = torch.stack(points, 1).reshape(b, p, w, d)
    mask = observed.any(1).reshape(b, p, w)
    ordered = torch.cat([fsys[:, :, a] for a in range(w)] + [mask.to(h.dtype)], -1)
    proj = model.evidence_compress
    pre = F.linear(ordered, proj.hidden.weight, proj.hidden.bias)
    e = F.linear(ordered, proj.skip.weight, proj.skip.bias)
    e = e + F.linear(F.gelu(pre), proj.correction.weight, proj.correction.bias)
    return torch.where(mask.any(-1, keepdim=True), e, 0.), fsys, mask, pre


def test_ordered_evidence_reference_and_position_specific_analytic_gradient():
    model = fixture().eval()
    with torch.no_grad():
        model.evidence_compress.correction.weight.normal_(std=.04)
        model.evidence_compress.skip.bias.fill_(.11)
    right = copy.deepcopy(model)
    h, observed = hidden(model)
    h_ref = h.detach().clone().requires_grad_()
    z, e = model.point_evidence(h, observed, False, need_tsad=False, need_rca=True)
    assert z is None
    expected, fsys, mask, pre = point_evidence_reference(right, h_ref, observed)
    matches(e, expected)
    assert not e[~mask.any(-1)].count_nonzero()
    signal = torch.randn_like(e)
    names = ['unpatch', 'point_pool', 'point_compress', 'evidence_compress']
    def leaves(m, encoded):
        return [encoded, *m.point_score[0].parameters(),
                *(p for name in names for p in getattr(m, name).parameters())]
    for x, y in zip(grads(e, leaves(model, h), signal),
                    torch.autograd.grad(expected, leaves(right, h_ref), signal, retain_graph=True)):
        matches(x, y)
    # Explicit derivative of the ordered projection wrt its eight separate coordinates.
    g = torch.where(mask.any(-1, keepdim=True), signal, 0.)
    slope = .5*(1+torch.erf(pre/math.sqrt(2))) + pre*torch.exp(-.5*pre.square())/math.sqrt(2*math.pi)
    layer = right.evidence_compress
    gu = g @ layer.skip.weight + ((g @ layer.correction.weight)*slope) @ layer.hidden.weight
    df = torch.autograd.grad(expected, fsys, signal)[0]
    matches(df, gu[..., :fsys.shape[-1]*fsys.shape[-2]].reshape_as(fsys))
    # Verify the *masked* derivative at the real point features via H gradients above.
    with torch.no_grad():
        model.point_score[1].weight.fill_(50)
        model.point_score[1].bias.fill_(-100)
        _, after = model.point_evidence(h, observed, False)
    matches(after, e)


def explicit_cell(cell, x, previous):
    ir, iz, inn = F.linear(x, cell.weight_ih, cell.bias_ih).chunk(3, -1)
    hr, hz, hn = F.linear(previous, cell.weight_hh, cell.bias_hh).chunk(3, -1)
    reset, update = (ir+hr).sigmoid(), (iz+hz).sigmoid()
    candidate = (inn+reset*hn).tanh()
    return update*previous + (1-update)*candidate


def test_gru_formula_vjp_jacobian_and_initialization():
    model = fixture()
    cell = model.gru_cell
    d = model.config.final_width
    lim = d**-.5
    for p in cell.parameters():
        assert p.detach().abs().max() <= lim and p.detach().std() > .1*lim
    x = torch.randn(2, d, dtype=torch.double, requires_grad=True)
    s = torch.randn_like(x, requires_grad=True)
    a, z = cell(x,s), explicit_cell(cell,x,s)
    matches(a,z)
    pr = [x,s,*cell.parameters()]
    g = torch.randn_like(z)
    for y, ref in zip(grads(a,pr,g), grads(z,pr,g)):
        matches(y,ref)
    x, s = x.detach()[0], s.detach()[0]
    ir, iz, inn = F.linear(x,cell.weight_ih,cell.bias_ih).chunk(3)
    hr, hz, hn = F.linear(s,cell.weight_hh,cell.bias_hh).chunk(3)
    reset, update = (ir+hr).sigmoid(), (iz+hz).sigmoid()
    cand = (inn+reset*hn).tanh()
    wr,wz,wn = cell.weight_hh.chunk(3)
    jr = (reset*(1-reset))[:,None]*wr
    jz = (update*(1-update))[:,None]*wz
    jn = (1-cand.square())[:,None]*(reset[:,None]*wn + hn[:,None]*jr)
    jac = torch.diag(update)+(s-cand)[:,None]*jz+(1-update)[:,None]*jn
    matches(torch.autograd.functional.jacobian(lambda prev: cell(x, prev), s), jac)


def dense_three_rounds(model, h, evidence, valid):
    b,n,p,d = h.shape
    nh = model.config.readout_heads
    en = model.acer_enorm(evidence)
    k,v = [op(en).reshape(b,p,nh,d//nh) for op in (model.acer_k,model.acer_v)]
    supported = valid[:, :, :, None, None] & valid.any(1)[:,None,None,None,:]
    pos = torch.arange(p,device=h.device)
    radius = model.config.acer_radius
    lag = (pos[:,None]-pos).clamp(-radius,radius)+radius
    mask = lambda a: torch.where(valid[...,None],a,0.)
    state, memory = mask(h), torch.zeros_like(h)
    for _ in range(3):
        q0=model.acer_qnorm(state)
        q=model.acer_q(q0).reshape(b,n,p,nh,d//nh)
        affinity=torch.einsum("bnphd,bvhd->bnphv",q,k)/math.sqrt(d//nh)
        # Direct positive masses: deliberately independent from the fused LSE/VJP.
        unnorm=affinity.masked_fill(~supported,-torch.inf).exp()
        rival_sum=unnorm.sum(1,keepdim=True)
        share=unnorm/torch.where(rival_sum>0,rival_sum,1.)
        time_mass=share*model.acer_lag[:,lag].permute(1,0,2).exp()
        time_sum=time_mass.sum(-1,keepdim=True)
        weights=time_mass/torch.where(time_sum>0,time_sum,1.)
        context=torch.einsum("bnphv,bvhd->bnphd",weights,v).reshape_as(h)
        a=mask(state+model.acer_out(model.acer_gate(q0).sigmoid()*context))
        memory=mask(explicit_cell(model.gru_cell,mask(model.gru_norm(a)),memory))
        j=mask(a+memory)
        state=mask(j+model.acer_ff(model.acer_ffnorm(j)))
    blocks=torch.where(valid,model.root_score(state).squeeze(-1),0.)
    z=torch.stack([torch.stack([
        blocks[bi,i][valid[bi,i]].logsumexp(0)-math.log(int(valid[bi,i].sum()))
        if valid[bi,i].any() else blocks[bi,i].sum()*0.
        for i in range(n)]) for bi in range(b)])
    return z,blocks


@pytest.mark.parametrize("query_tile,channel_tile,remat", [(16,8,False),(2,2,True)])
def test_entire_recurrent_tiled_head_and_backward_against_dense(query_tile,channel_tile,remat):
    torch.manual_seed(714)
    m=fixture(acer_backend="tiled",acer_query_tile=query_tile,acer_channel_tile=channel_tile,
              acer_key_tile=2).train()
    with torch.no_grad():m.acer_lag.normal_(std=.3)
    ref=copy.deepcopy(m)
    h,obs=hidden(m)
    valid=obs.unflatten(-1,(-1,8)).any(-1)
    e=torch.randn_like(h[:,0],requires_grad=True)
    h0=h.detach().clone().requires_grad_()
    e0=e.detach().clone().requires_grad_()
    counts={"acer_k":0, "acer_v":0}
    def counter(key):
        def add(mod,args,output):
            counts[key]+=1
        return add
    handles=[getattr(m,key).register_forward_hook(counter(key)) for key in counts]
    try:
        z, ok, blocks=m.root_from_evidence(h,e,valid,remat,return_blocks=True)
    finally:
        for handle in handles:handle.remove()
    assert counts=={"acer_k":1,"acer_v":1}
    z0, blocks0=dense_three_rounds(ref,h0,e0,valid)
    matches(z,z0);matches(blocks,blocks0)
    assert torch.equal(ok,valid.any(-1))
    params=[name for name,_ in m.named_parameters()
            if name.startswith(("acer_","gru_","root_score."))]
    def leaf(model,rx,ev):
        named=dict(model.named_parameters())
        return [rx,ev]+[named[name] for name in params]
    signal=torch.randn_like(z)
    for name,a,b in zip(["H","E"]+params,grads(z,leaf(m,h,e),signal),
                        grads(z0,leaf(ref,h0,e0),signal)):
        matches(a,b,name)
        if name=="H":assert not a[~valid].count_nonzero()
        if name=="E":assert not a[~valid.any(1)].count_nonzero()
