"""Paired VJPs on genuinely recurrent inputs, including the qualified BF16 GRU path."""
import copy
from dataclasses import replace

import pytest
import torch

from shifted_attention.config import TraceConfig, ModelConfig
from shifted_attention.model import SRSAACER, SRSA
from shifted_attention.attention import GaugeFixedKeyProjection

DEVICES=["cpu"]+(["cuda"] if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else [])


def relative_l2(candidate,reference):
    return (candidate-reference).norm()/reference.norm().clamp_min(1e-7)


@pytest.mark.parametrize("device",DEVICES)
def test_mixed_precision_gru_forward_and_cross_round_vjp(device):
    torch.manual_seed(4321)
    reference=SRSAACER(TraceConfig.fixture()).to(device)
    candidate=copy.deepcopy(reference)
    candidate.config=replace(reference.config,gru_precision="bf16_matmul_fp32_state")
    d=candidate.config.final_width
    x=torch.randn(5,7,d,device=device,requires_grad=True)
    s=torch.randn_like(x,requires_grad=True)
    u=x.detach().clone().requires_grad_()
    t=s.detach().clone().requires_grad_()
    def traverse(model,receiver,memory):
        with torch.autocast(device_type=device,dtype=torch.bfloat16):
            for _ in range(3):
                memory=model._trace_gru(receiver,memory)
                assert memory.dtype==torch.float32
                receiver=receiver+memory
        return memory
    expected=traverse(reference,x,s)
    actual=traverse(candidate,u,t)
    assert relative_l2(actual,expected)<.012
    signal=torch.randn_like(expected)
    def derivatives(y,model,rx,old):
        return torch.autograd.grad(y,[rx,old,*model.gru_cell.parameters()],signal)
    for got,want in zip(derivatives(actual,candidate,u,t),derivatives(expected,reference,x,s)):
        assert torch.isfinite(got).all() and relative_l2(got,want)<.025


@pytest.mark.parametrize("device",DEVICES)
def test_production_precision_point_readout_matches_srsa(device):
    torch.manual_seed(922)
    new=SRSAACER(TraceConfig.fixture()).to(device).eval()
    old=SRSA(ModelConfig.fixture()).to(device).eval()
    names=("unpatch","point_pool","point_compress","point_score")
    for name in names:getattr(old,name).load_state_dict(getattr(new,name).state_dict())
    # The gauge-fixed backbone is preserved. The restored point PMA is the exact
    # old SRSA parameterization, for which BF16 key-bias gradients may round nonzero.
    assert isinstance(new.blocks[0].time_attention.k_proj,GaugeFixedKeyProjection)
    assert not isinstance(new.point_pool.attention.k_proj,GaugeFixedKeyProjection)
    with torch.no_grad():
        new.point_pool.attention.k_proj.bias.normal_(std=.5)
        old.point_pool.attention.k_proj.bias.copy_(new.point_pool.attention.k_proj.bias)
    h=torch.randn(2,3,5,new.config.final_width,device=device,requires_grad=True)
    u=h.detach().clone().requires_grad_()
    o=torch.rand(2,3,5*8,device=device)>.3
    o[1]=False
    with torch.autocast(device_type=device,dtype=torch.bfloat16):
        expected=old._point_chunk(u,o)
        actual,_=new._point_evidence_chunk(h,o,need_rca=False,need_tsad=True)
    signal=torch.randn_like(expected)
    def gradients(y,m,x):
        return torch.autograd.grad(y,[x,*[p for name in names for p in getattr(m,name).parameters()]],signal)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    for got,want in zip(gradients(actual,new,h),gradients(expected,old,u)):
        torch.testing.assert_close(got,want,rtol=.015,atol=.0005)
