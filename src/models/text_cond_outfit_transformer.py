"""Text-conditioned OutfitTransformer (What2Wear selector).

Adds one request token to the replicated OutfitTransformer (CLIP variant):

    s(q, O) = sigmoid( f([t_task ; W q + t_req ; e_1, ..., e_k])_0 )

q is the L2-normalised FashionCLIP text embedding of the request (512-d).
W (512 -> 1024) is initialised as [I; I], so at the start the request token
looks like an item whose image and name both match the request; t_req is a
learned type vector (initialised at 0). Every other weight is warm-started
from the replicated compatibility (CP) checkpoint.
"""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .outfit_clip_transformer import OutfitCLIPTransformer, OutfitCLIPTransformerConfig

NEW_PARAMS = ('req_proj.weight', 'req_proj.bias', 'req_type')


@dataclass
class TextCondOutfitTransformerConfig(OutfitCLIPTransformerConfig):
    d_text: int = 512


class TextCondOutfitTransformer(OutfitCLIPTransformer):

    def __init__(self, cfg: Optional[TextCondOutfitTransformerConfig] = None):
        cfg = cfg if cfg is not None else TextCondOutfitTransformerConfig()
        super().__init__(cfg)
        d = self.item_enc.d_embed
        self.req_proj = nn.Linear(cfg.d_text, d)
        with torch.no_grad():
            self.req_proj.weight.zero_()
            self.req_proj.bias.zero_()
            k = min(cfg.d_text, d // 2)
            eye = torch.eye(k)
            self.req_proj.weight[:k, :k] = eye
            self.req_proj.weight[d // 2:d // 2 + k, :k] = eye
        self.req_type = nn.Parameter(torch.zeros(d))

    def request_token(self, q: torch.Tensor) -> torch.Tensor:
        """q: [B, d_text] normalised text embeddings -> [B, d_embed]."""
        return self.req_proj(q) + self.req_type


def _strip_module(state_dict):
    return {k.replace('module.', ''): v for k, v in state_dict.items()}


def load_textcond(checkpoint: Optional[str] = None, cp_checkpoint: Optional[str] = None,
                  device: str = 'cuda') -> TextCondOutfitTransformer:
    """Load a trained text-conditioned model (checkpoint) or build one
    warm-started from a replicated CP checkpoint (cp_checkpoint)."""
    if checkpoint:
        sd = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model = TextCondOutfitTransformer(TextCondOutfitTransformerConfig(**sd['config']))
        model.load_state_dict(_strip_module(sd['model']), strict=True)
        print(f'Loaded text-conditioned model from {checkpoint}')
    elif cp_checkpoint:
        sd = torch.load(cp_checkpoint, map_location='cpu', weights_only=False)
        model = TextCondOutfitTransformer(TextCondOutfitTransformerConfig(**sd.get('config', {})))
        missing, unexpected = model.load_state_dict(_strip_module(sd['model']), strict=False)
        assert not unexpected, f'unexpected keys: {unexpected}'
        assert set(missing) == set(NEW_PARAMS), f'missing keys: {missing}'
        print(f'Warm-started text-conditioned model from CP checkpoint {cp_checkpoint}')
    else:
        raise ValueError('give checkpoint or cp_checkpoint')
    return model.to(device)
