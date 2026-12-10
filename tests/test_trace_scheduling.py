"""The six-card schedule retains original indices and charges both views and validation."""
from types import SimpleNamespace

import numpy as np
import pytest

from shifted_attention.config import ACERConfig, SlotACERConfig, TraceConfig
from shifted_attention.profiling import forward_flops
from shifted_attention.train import training_config
from shifted_attention.validation import validation_shards
from shifted_attention.view_schedule import view_work
from launch_trace.production import admission


def test_heterogeneous_validation_preserves_every_index_and_both_geometry_axes():
    # High T/low N and low T/high N on the same small GPU must never turn into
    # a fictitious high T/high N rectangle. The last rank can do the latter.
    small={"evaluation_limits":[[2048,128],[8192,16]]}
    large={"evaluation_limits":[[8192,128]]}
    cards=[small]*5+[large]
    cases=[(2048,128),(8192,16),(8192,128),(2049,17),(2048,127),
           (8000,15),(2050,127),(512,1),(8192,16),(2048,128)]
    table=np.array(cases*3,dtype=[('t','i4'),('n','i4')])
    order=np.random.default_rng(682).permutation(len(table))[:-2]
    shards=validation_shards(table,order,cards)
    assert len(shards)==6
    assert np.array_equal(np.sort(np.concatenate(shards)),np.sort(order))
    for rank,part in enumerate(shards):
        assert len(part)>0
        assert np.array_equal(part,order[np.isin(order,part)])
        for t,n in table[part]:
            assert any(t<=max_t and n<=max_n for max_t,max_n in cards[rank]["evaluation_limits"])
            if t>2048 and n>16:assert rank==5
    again=validation_shards(table,order,cards)
    for a,b in zip(again,shards):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("bad",[(8193,1),(1,129),(4096,64)])
def test_uncovered_validation_shape_is_explicitly_rejected(bad):
    cards=[{"evaluation_limits":[[2048,128],[8192,16]]} for _ in range(6)]
    table=np.array([(2048,128),(8192,16),bad],dtype=[('t','i4'),('n','i4')])
    with pytest.raises(ValueError,match="No validation rank"):
        validation_shards(table,np.array([1,2,0]),cards)


@pytest.mark.parametrize("t,n",[(8,1),(101,4),(4096,64),(8192,128)])
def test_trace_flops_and_schedule_charge_three_rounds_only_on_the_clean_view(t,n):
    cfg=TraceConfig()
    d,w=512,8
    b=1
    p=(t+w-1)//w
    k=round(n*(.15*p-.15**p))
    terms=forward_flops(cfg,b,t,n,k)
    nt=b*n*p
    # Point PMA MHA includes Q/K/V/O and both mats; the seed FFN is 16 D² per seed.
    pma=4*(2+n)*d*d+4*2*n*d
    point_corrected=4*2*d*d+2*d*d
    point=2*nt*w*d*d + b*p*w*(pma+16*2*d*d+point_corrected+2*d)
    ordered=b*p*(4*(w*d+w)*d+2*d*d)
    six_affines=3*12*nt*d*d
    slot=4*b*p*d*d+3*(22*nt*d*d+4*nt*p*d)+2*nt*d
    assert terms['point_readout']==point
    assert terms['root_readout']==ordered+six_affines+slot
    assert terms['auxiliary_decoder']==k*w*(6*d*d+2*d)
    assert terms['slot_replay_work']==3*2*nt*p*d
    assert terms['slot_affinity_elements_all_rounds']==3*b*cfg.readout_heads*n*p*p
    work=view_work(cfg,t,n)
    assert work["masked"]==terms["tokenizer"]+terms["encoder"]+terms["auxiliary_decoder"]
    assert work["clean"]==terms["total"]+terms["slot_replay_work"]
    assert work["clean"]+work["masked"]==work["joint"]+terms["tokenizer"]


def launch_args(**updates):
    defaults=dict(system="F",fixture=False,patch_chunk=None,source_chunk=None,
                  channel_chunk=None,time_chunk=None)
    return SimpleNamespace(**{**defaults,**updates})


def test_training_dispatch_requires_explicit_trace_id_and_preserves_archives():
    trace=TraceConfig.expected_architecture
    assert type(training_config(launch_args())) is SlotACERConfig
    assert type(training_config(launch_args(normalization_mode="slot_channel_time"))) is SlotACERConfig
    assert type(training_config(launch_args(normalization_mode="temporal_softmax"))) is ACERConfig
    for cfg in (SlotACERConfig,ACERConfig):
        historical=training_config(launch_args(architecture_id=cfg.expected_architecture))
        assert type(historical) is cfg and not historical.is_trace
    cfg=training_config(launch_args(architecture_id=trace))
    assert cfg.is_trace and cfg.acer_iterations==3 and cfg.gru_hidden_size==512
    tiny=training_config(launch_args(architecture_id=trace,fixture=True))
    assert tiny.gru_hidden_size==tiny.final_width!=512
    with pytest.raises(ValueError):training_config(launch_args(architecture_id=trace,normalization_mode="temporal_softmax"))
    with pytest.raises(ValueError):training_config(launch_args(architecture_id=SlotACERConfig.expected_architecture,gru_precision="fp32"))


def test_admission_counts_validation_time_and_requires_six_distinct_ranks():
    sha='a'*40
    timing={'warmup_updates':8,'measured_updates':96,'mean_seconds_per_update':6.,
            'ranks':[{'rank':r,'git_commit':sha} for r in range(6)]}
    validation={'sha':sha,'normalization_mode':'slot_channel_time','overhead_budget_hours':12.}
    accepted=admission(timing,sha,validation)
    assert accepted['pure_training_hours']==50
    assert accepted['conservative_hours']==pytest.approx(50*1.1+12)
    with pytest.raises(RuntimeError,match='72h'):
        admission(timing,sha,{**validation,'overhead_budget_hours':18})
    with pytest.raises(ValueError):admission({**timing,'ranks':[timing['ranks'][0]]*6},sha,validation)
