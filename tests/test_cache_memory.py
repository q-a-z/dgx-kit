import copy
from types import SimpleNamespace

import pytest

from dgxkit.sizing import GIB, plan
from dgxkit.recipes import Recipe

GDN={'num_hidden_layers':4,'layer_types':['linear_attention']*3+['full_attention'],
     'hidden_size':2048,'num_attention_heads':16,'num_key_value_heads':2,'head_dim':256,
     'linear_num_key_heads':16,'linear_num_value_heads':32,'linear_key_head_dim':128,
     'linear_value_head_dim':128,'linear_conv_kernel_dim':4,'mamba_ssm_dtype':'float32'}
DENSE={'num_hidden_layers':4,'num_attention_heads':8,'num_key_value_heads':2,'head_dim':64}


def test_engine_reserve_is_removed_before_admitting_fixed_kv():
    p=plan(DENSE, GIB, 11*GIB, kv_cache_bytes=GIB, max_context=1024, min_concurrency=1)
    assert not p.fits
    assert p.total_bytes+8*GIB>11*GIB


def test_every_successful_plan_keeps_engine_and_system_reserves():
    for available in (12,20,40):
        p=plan(DENSE,GIB,available*GIB,max_context=4096,min_context=4096,cap_pool=False)
        if p.fits:assert p.total_bytes+8*GIB<=available*GIB


def test_gdn_state_is_not_fp8_and_is_sharded_by_tp():
    from dgxkit.cache_memory import cache_memory
    c=cache_memory(GDN,'fp8',engine='vllm',concurrency=4)
    conv=(16*128*2+32*128)*3*2
    recurrent=32*128*128*4
    assert c.hybrid_state_bytes>=3*(conv+recurrent)*4
    assert cache_memory(GDN,'bf16',engine='vllm',concurrency=4).hybrid_state_bytes==c.hybrid_state_bytes
    assert cache_memory(GDN,'fp8',engine='vllm',concurrency=4,tp=2).hybrid_state_bytes==c.hybrid_state_bytes//2


def test_unknown_recurrent_layout_never_becomes_zero_memory():
    from dgxkit.cache_memory import cache_memory
    c={**DENSE,'layer_types':['linear_attention']*3+['full_attention']}
    with pytest.raises(ValueError,match='state'):cache_memory(c,'fp8',engine='vllm',concurrency=4)


def test_qwen4_ple_is_replicated_and_qsa_is_additional_cache():
    from dgxkit.cache_memory import cache_memory
    cfg={**GDN,'hc_count':4,'ngram_size':3,'ple_layer_ids':[2], 'ple_conv_kernel_size':4,
         'indexer_head_dim':128,'indexer_kv_heads':1,'indexer_compress_ratio':4}
    plain=cache_memory(GDN,'fp8',engine='trtllm',concurrency=4,tp=2)
    full=cache_memory(cfg,'fp8',engine='trtllm',concurrency=4,tp=2)
    assert full.hybrid_state_bytes>plain.hybrid_state_bytes
    assert full.auxiliary_per_token>0
    assert full.target_per_token==plain.target_per_token


def test_external_draft_kv_increases_total_but_not_target_pool():
    args=dict(max_context=4096,min_context=4096,min_concurrency=4,cap_pool=True,engine='vllm')
    plain=plan(DENSE,GIB,40*GIB,**args)
    draft=plan(DENSE,GIB,40*GIB,draft_config=DENSE,draft_method='draft_model',**args)
    assert draft.draft_kv_bytes>0
    assert draft.kv_bytes==plain.kv_bytes
    assert draft.total_bytes==plain.total_bytes+draft.draft_kv_bytes


def test_sliding_only_dflash_and_nested_dspark_have_nonzero_cache():
    from dgxkit.cache_memory import cache_memory
    draft={**DENSE,'layer_types':['sliding_attention']*4}
    for config in (draft,{'transformer_layer_config':draft}):
        c=cache_memory(DENSE,'fp8',engine='vllm',concurrency=4,draft_config=config,draft_method='dflash2')
        assert c.draft_per_token>0


def test_native_mtp_counts_only_predictor_layers_and_not_weights_again():
    from dgxkit.cache_memory import cache_memory
    config={**GDN,'mtp_num_hidden_layers':1}
    c=cache_memory(config,'fp8',engine='trtllm',concurrency=4,draft_method='mtp',num_speculative_tokens=3)
    assert c.draft_per_token==2*1*2*256*2
    assert c.hybrid_state_bytes>cache_memory(config,'fp8',engine='trtllm',concurrency=4).hybrid_state_bytes


def test_missing_external_draft_config_blocks_planning():
    with pytest.raises(ValueError,match='draft'):
        plan(DENSE,GIB,40*GIB,engine='vllm',draft_method='draft_model')


def test_sglang_state_pool_cap_reaches_command():
    from dgxkit.control import engine_command
    p=plan(GDN,GIB,100*GIB,engine='sglang',max_context=4096,min_concurrency=4,cap_pool=True)
    r=Recipe('x','local/x',engine='sglang',config=GDN,min_concurrency=4)
    cmd=engine_command(r,p,8000,'/models')
    assert cmd[cmd.index('--max-mamba-cache-size')+1]==str(p.state_pool_size)
    assert p.state_pool_size>=4


def test_cache_budget_never_changes_input_config():
    from dgxkit.cache_memory import cache_memory
    c=copy.deepcopy(GDN);original=copy.deepcopy(c)
    cache_memory(c,'fp8',engine='sglang',concurrency=4,draft_config=DENSE,draft_method='dflash2')
    assert c==original


def test_vllm_receives_combined_cache_budget_not_only_target_kv():
    from dgxkit.control import engine_command
    p=plan(GDN,GIB,100*GIB,engine='vllm',max_context=4096,min_concurrency=4,
           cap_pool=True,draft_config=DENSE,draft_method='dflash2',num_speculative_tokens=3)
    r=Recipe('x','local/x',engine='vllm',config=GDN,min_concurrency=4)
    cmd=engine_command(r,p,8000,'/models')
    assert int(cmd[cmd.index('--kv-cache-memory-bytes')+1])==p.cache_bytes
    assert p.cache_bytes==p.kv_bytes+p.draft_kv_bytes+p.hybrid_state_bytes+p.auxiliary_kv_bytes
    assert p.total_bytes==int(GIB*1.1)+p.cache_bytes+p.engine_reserve_bytes


def test_api_loads_external_draft_config_without_persisting_recipe(tmp_path,monkeypatch):
    import json
    from dgxkit import api_models
    draft=tmp_path/'draft';draft.mkdir();(draft/'config.json').write_text(json.dumps(DENSE))
    s=SimpleNamespace(models_root=str(tmp_path),root='/')
    r=Recipe('x','local/x',engine='vllm',config=DENSE,draft_path=str(draft),draft_method='draft_model',
             max_context=4096,min_concurrency=4,weights_bytes=GIB)
    before=r.to_dict()
    monkeypatch.setattr(api_models,'available_bytes',lambda s:100*GIB)
    monkeypatch.setattr(api_models,'total_bytes',lambda s:120*GIB)
    p=api_models.plan_for(s,r)
    assert p.fits and p.draft_kv_bytes>0
    assert r.to_dict()==before


def test_fp32_conv_override_is_not_treated_as_bf16():
    from dgxkit.cache_memory import cache_memory
    base=cache_memory(GDN,'fp8',engine='vllm',concurrency=4)
    fp32=cache_memory(GDN,'fp8',engine='vllm',concurrency=4,conv_dtype='float32')
    assert fp32.hybrid_state_bytes>base.hybrid_state_bytes


def test_combined_draft_and_auxiliary_cache_cannot_overcommit_fixed_pool():
    config={**GDN,'indexer_head_dim':128,'indexer_kv_heads':1,'indexer_compress_ratio':4}
    p=plan(config,GIB,13*GIB,engine='vllm',kv_dtype='fp8',max_context=131072,
           min_concurrency=4,kv_cache_bytes=GIB,draft_config=DENSE,draft_method='draft_model')
    assert not p.fits
    assert p.draft_kv_bytes>0 and p.auxiliary_kv_bytes>0 and p.hybrid_state_bytes>0
    assert p.required_bytes>13*GIB
