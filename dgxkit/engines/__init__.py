from .atlas import AtlasAdapter
from .llamacpp import LlamaCppAdapter
from .sglang import SglangAdapter
from .trtllm import TrtllmAdapter
from .vllm import VllmAdapter
from .flare import FlareAdapter
from .velogb10 import VeloGB10Adapter
from .tensorfold import TensorFoldAdapter

ADAPTERS = {"vllm": VllmAdapter, "flare": FlareAdapter, "sglang": SglangAdapter, "llamacpp": LlamaCppAdapter, "atlas": AtlasAdapter,
            "trtllm": TrtllmAdapter, "velogb10": VeloGB10Adapter, "tensorfold": TensorFoldAdapter}


def adapter_for(engine: str, base_url: str):
    return ADAPTERS[engine](base_url)
