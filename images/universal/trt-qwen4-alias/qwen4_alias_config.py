"""Normalize Qwen4-MoE names onto TensorRT-LLM's Qwen4Exp implementation."""
from copy import deepcopy


ARCHITECTURES = {
    'Qwen4MoeForConditionalGeneration': 'Qwen4ExpForConditionalGeneration',
    'Qwen4MoeForCausalLM': 'Qwen4ExpForCausalLM',
}


def normalize_qwen4_moe_config(config: dict) -> dict:
    result = deepcopy(config)
    model_type = result.get('model_type')
    if model_type not in {'qwen4_moe', 'qwen4_moe_text'}:
        return result
    result['model_type'] = 'qwen4_exp_text' if model_type.endswith('_text') else 'qwen4_exp'
    result['architectures'] = [ARCHITECTURES.get(a, a) for a in result.get('architectures', [])]
    for name, canonical in (('text_config', 'qwen4_exp_text'), ('vision_config', 'qwen4_exp_vision')):
        section = result.get(name)
        if isinstance(section, dict):
            section['model_type'] = canonical
            if 'architectures' in section:
                section['architectures'] = [ARCHITECTURES.get(a, a) for a in section['architectures']]
    return result
