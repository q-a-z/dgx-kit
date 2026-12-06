from types import SimpleNamespace
from dgxkit.memory_estimate import account, draft_estimate, GIB
from dgxkit.recipes import Recipe
from dgxkit.kv_estimate import estimate
import json

CFG = {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128, "hidden_size": 1024}

def target():
    return {"tp": 2, "context": 8192, "requests": 4, "minimum_per_node": GIB, "bytes_per_node": GIB}

def snapshots():
    return [{"rank": i, "label": str(i), "available_bytes": free, "total_bytes": 128*GIB, "checkpoints": {"/target": {"present": True, "bytes": 20*GIB, "signature": "t"}, "/draft": {"present": True, "bytes": 2*GIB, "signature": "d"}}} for i,free in enumerate((80*GIB, 10*GIB))]

def test_per_node_bottleneck_and_weight_split():
    r=Recipe("x","local/x", cluster={"workers":[{}]})
    nodes=account(r,target(),{"tp":2,"bytes_per_node":2*GIB},snapshots(),"/target","/draft")
    assert nodes[0]["target_weights"]==10*GIB and nodes[0]["draft_weights"]==GIB
    assert nodes[0]["status"]=="estimated_fit" and nodes[1]["status"]=="does_not_fit"
    assert nodes[0]["required_bytes"]==sum(nodes[0][k] for k in ("target_weights","draft_weights","target_kv","draft_kv","runtime_reserve","os_reserve"))

def test_unknown_peer_and_unknown_draft_never_green():
    r=Recipe("x","local/x")
    s=snapshots();s[1]={"rank":1,"label":"peer","available_bytes":None,"error":"unreachable"}
    nodes=account(r,target(),{"tp":2,"bytes_per_node":None,"reason":"unknown draft"},s,"/target","/draft")
    assert all(n["status"]=="unknown" for n in nodes)
    assert all(n["required_bytes"] is None for n in nodes)

def test_fixed_target_pool_is_used_and_insufficient_pool_rejected():
    r=Recipe("x","local/x",kv_cache_bytes=GIB//2)
    nodes=account(r,target(),{"tp":2,"bytes_per_node":0},snapshots(),"/target",None)
    assert nodes[0]["target_kv"]==GIB//2 and nodes[0]["status"]=="does_not_fit"

def test_nested_dspark_sliding_draft_and_separate_dtype(tmp_path):
    p=tmp_path/'draft';p.mkdir();(p/'config.json').write_text(json.dumps({"transformer_layer_config":{**CFG,"layer_types":["sliding_attention"]*4}}))
    r=Recipe("x","local/x",draft_path=str(p),num_speculative_tokens=7,kv_cache_dtype="fp8")
    d=draft_estimate(r,target(),str(tmp_path))
    assert d["bytes_per_token"]==2048 and d["bytes_per_node"]>0
    r.speculative_extra={"draft_tensor_parallel_size":1}
    assert draft_estimate(r,target(),str(tmp_path))["bytes_per_token"]==4096

def test_target_sliding_is_not_silently_zero():
    r=Recipe("x","local/x",config={**CFG,"layer_types":["sliding_attention"]*4})
    assert estimate(r)["bytes_per_token"]==4096


def test_slow_peer_does_not_block_kv_or_duplicate_probe(tmp_path, monkeypatch):
    import threading,time
    import dgxkit.memory_estimate as module
    release = threading.Event()
    entered = threading.Event()
    calls = []
    def slow(*args):
        calls.append(True)
        entered.set()
        release.wait(2)
        return 255, ''
    monkeypatch.setattr(module, 'read_peer', slow)
    monkeypatch.setattr(module, 'checkpoint_probe', lambda *args: snapshots()[0])
    s=SimpleNamespace(models_root=str(tmp_path),root='/')
    r=Recipe('x','local/x',config=CFG,path='/target',cluster={'workers':[{'host':'peer'}]})
    try:
        begin=time.monotonic()
        one=module.enrich(s,r,{**target(),'available':True})
        assert time.monotonic()-begin<0.25 and one['memory_pending']
        assert entered.wait(1)
        two=module.enrich(s,r,{**target(),'available':True})
        assert two['memory_pending'] and len(calls)==1
        assert two['bytes_per_node']==target().get('bytes_per_node')
    finally:
        release.set()
        s.kv_memory_background['pool'].shutdown(wait=True)


def test_completed_old_sample_is_not_relabelled_fresh(tmp_path, monkeypatch):
    import threading,time
    from concurrent.futures import Future, ThreadPoolExecutor
    import dgxkit.memory_estimate as module
    old=snapshots()[0]
    old['_sampled_at']=time.monotonic()-61
    future=Future();future.set_result((time.monotonic()-60,old))
    pool=ThreadPoolExecutor(max_workers=1)
    s=SimpleNamespace(models_root=str(tmp_path),root='/',kv_memory_background={'lock':threading.Lock(),'cache':{},'pending':{(None,('/target',)):future},'pool':pool})
    monkeypatch.setattr(module,'checkpoint_probe',lambda *args:snapshots()[0])
    r=Recipe('x','local/x',config=CFG,path='/target')
    try:
        result=module.enrich(s,r,{**target(),'tp':1,'available':True})
        assert result['nodes'][0]['available_bytes'] is None
        assert result['nodes'][0]['status']=='unknown'
        assert result['nodes'][0]['sample_age_seconds']>=60
    finally:
        pool.shutdown(wait=True)
