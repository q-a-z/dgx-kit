"""Apply a narrow, source-checked Qwen4-MoE compatibility patch."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(sys.argv[1])
HERE = Path(__file__).parent
EXPECTED = json.loads((HERE/'source-sha256.json').read_text())


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f'Unexpected runtime source around {old[:80]!r}')
    return text.replace(old, new)


files = {name:(ROOT/name).read_text() for name in EXPECTED}
for name, text in files.items():
    if hashlib.sha256(text.encode()).hexdigest() != EXPECTED[name]:
        raise ValueError(f'Unreviewed source: {name}')

name = '_torch/configs/qwen4_exp.py'
files[name] += '''

from .qwen4_alias_config import normalize_qwen4_moe_config


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpConfig.from_dict(normalize_qwen4_moe_config(config_dict), **kwargs)


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpTextConfig.from_dict(normalize_qwen4_moe_config(config_dict), **kwargs)
'''
name = '_torch/configs/__init__.py'
files[name] = replace(files[name], '    Qwen4ExpVisionConfig,\n)', '    Qwen4ExpVisionConfig,\n    Qwen4MoeConfig,\n    Qwen4MoeTextConfig,\n)')
files[name] = replace(files[name], '        "qwen4_exp": Qwen4ExpConfig,', '        "qwen4_exp": Qwen4ExpConfig,\n        "qwen4_moe": Qwen4MoeConfig,\n        "qwen4_moe_text": Qwen4MoeTextConfig,')
name = '_torch/pyexecutor/config_utils.py'
files[name] = replace(files[name], '    model_type = config_dict.get("model_type")\n    architectures = config_dict.get("architectures") or []', '    from tensorrt_llm._torch.configs.qwen4_alias_config import normalize_qwen4_moe_config\n    config_dict = normalize_qwen4_moe_config(config_dict)\n    model_type = config_dict.get("model_type")\n    architectures = config_dict.get("architectures") or []')
name = '_torch/models/modeling_qwen4_exp.py'
for suffix in ('ForCausalLM', 'ForConditionalGeneration'):
    old = f'@register_auto_model("Qwen4Exp{suffix}")'
    files[name] = replace(files[name], old, f'@register_auto_model("Qwen4Moe{suffix}")\n'+old)
name = '_torch/models/checkpoints/hf/qwen4_exp_weight_mapper.py'
for suffix in ('ForCausalLM', 'ForConditionalGeneration'):
    old = f'@register_mapper("HF", "Qwen4Exp{suffix}")'
    files[name] = replace(files[name], old, f'@register_mapper("HF", "Qwen4Moe{suffix}")\n'+old)
name = '_torch/models/_arch_index.py'
text = (ROOT/name).read_text()
old = '    "Qwen4ExpForCausalLM": "modeling_qwen4_exp",'
if text.count(old) != 2:
    raise ValueError('Unreviewed lazy model index')
files[name] = text.replace(old, '    "Qwen4MoeForCausalLM": "modeling_qwen4_exp",\n    "Qwen4MoeForConditionalGeneration": "modeling_qwen4_exp",\n'+old, 1)

for name,text in files.items():
    ast.parse(text, filename=name)
for name,text in files.items():
    path = ROOT/name
    path.write_text(text)
    os.utime(path, (0,0))
    os.utime(path.parent, (0,0))
helper = ROOT/'_torch/configs/qwen4_alias_config.py'
helper.write_text((HERE/'qwen4_alias_config.py').read_text())
os.utime(helper,(0,0));os.utime(helper.parent,(0,0))
print(json.dumps({name:hashlib.sha256(text.encode()).hexdigest() for name,text in files.items()}))
