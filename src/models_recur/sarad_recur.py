import torch
import torch.nn as nn
import einops
class Patching(nn.Module):
    def __init__(self,num_patches):
        super().__init__()
        self.num_patches=num_patches
    def forward(self,x):
        return einops.rearrange(x,"b (p s) n -> b p n s", p=self.num_patches)
class SpatialEncoding(nn.Module):
    def __init__(self,input_size,model_size):
        super().__init__()
        self.encoding=nn.Parameter(
            torch.randn(1,1,input_size,model_size)
        )
    def forward(self):
        return self.encoding
class Embedding(nn.Module):
    def __init__(self,input_size,patch_size,model_size,dropout):
        super().__init__()
        self.value_proj=nn.Linear(patch_size,model_size)
        self.spatial_encoding=SpatialEncoding(input_size,model_size)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        z=self.value_proj(x)
        z=z+self.spatial_encoding()
        return self.dropout(z)
class Attention(nn.Module):
    def __init__(self,input_size,model_size,num_heads,dropout,bias,is_diagonal_masked):
        super().__init__()
        if model_size % num_heads != 0:
            raise ValueError("model_size must be divisible by num_heads")
        self.input_size=input_size
        self.model_size=model_size
        self.num_heads=num_heads
        self.head_size=model_size//num_heads
        self.is_diagonal_masked = is_diagonal_masked
        self.q_proj = nn.Linear(model_size, model_size, bias=bias)
        self.k_proj = nn.Linear(model_size, model_size, bias=bias)
        self.v_proj = nn.Linear(model_size, model_size, bias=bias)
        self.out_proj = nn.Linear(model_size, model_size, bias=bias)
        self.dropout = nn.Dropout(dropout)
class SpatialEncoder(nn.Module):
    def __init__(self,input_size,model_size,feedforward_size,num_heads,dropout,bias,is_diagonal_masked):
        super().__init__()
        self.num_heads=num_heads
        self.attention = Attention(
            input_size=input_size,
            model_size=model_size,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            is_diagonal_masked=is_diagonal_masked,
        )
        self.norm1 = nn.LayerNorm(model_size)
        self.norm2 = nn.LayerNorm(model_size)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_size, feedforward_size, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_size, model_size, bias=bias),
            nn.Dropout(dropout),
        )
    def forward(self,x: torch.Tensor,assoc):
        if x.dim()==4:
            batch_size, num_patches, input_size, model_size = x.shape
            z=x.view(batch_size * num_patches, input_size, model_size)
        else:
            z=x
        attention_out,assoc=self.attention(z,z,z,assoc)
        z=self.norm1(z+self.dropout(attention_out))
        z=self.norm2(z+self.feed_forward(z))
        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            assoc = assoc.view(batch_size, num_patches, self.num_heads, input_size, input_size)
        return z, assoc
class Decoder(nn.Module):
    def __init__(self, patch_size,model_size):
        super().__init__()
        self.norm=nn.LayerNorm(model_size)
        self.proj=nn.Linear(model_size,patch_size)
    def forward(self,x):
        return self.proj(self.norm(x))
class Unpatching(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,x):
        return einops.rearrange(x, "b p n s -> b (p s) n")
class TransitionDetector(nn.Module):
    def __init__(self,input_size,num_heads, detector_size):
        super().__init__()
        self.input_size=input_size
        self.num_heads=num_heads
        self.mlp=nn.Sequential(
            nn.Linear(num_heads*input_size,detector_size),
            nn.ReLU(),
            nn.Linear(detector_size,num_heads*input_size),
            nn.ReLU()
        )
    def forward(self,assoc_all):
        assoc_detached=assoc_all.detach()
        transition_assoc = assoc_detached[:, :, 0] - assoc_detached[:, :, 1]
        transition_assoc = torch.relu(transition_assoc)
        q_trans = transition_assoc[:, -1].sum(dim=-2)
        q_trans_bar = self.mlp(q_trans.flatten(1)).reshape_as(q_trans)
        return transition_assoc, q_trans, q_trans_bar
class PrototypeMemory(nn.Module):
    def __init__(self,input_size,num_heads,memory_size,temperature,momentum,ignore_self_assoc,init_noise,hard_match):
        super().__init__()
        self.input_size = input_size
        self.num_heads = num_heads
        self.memory_size = memory_size
        self.temperature = temperature
        self.momentum = momentum
        self.ignore_self_assoc = ignore_self_assoc
        self.hard_match = hard_match

        memory = self._build_initial_memory(input_size, num_heads, memory_size, init_noise)
        self.register_buffer("memory", memory)
        self.register_buffer("update_count", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def _build_initial_memory(
            input_size,
            num_heads,
            memory_size,
            init_noise,
    ):
        base = torch.ones(input_size, input_size)
        base = base - torch.eye(input_size)
        base = base / base.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        base = base.unsqueeze(0).repeat(num_heads, 1, 1)

        if memory_size > 1:
            base = base.unsqueeze(0).repeat(memory_size, 1, 1, 1)
            if init_noise > 0:
                base = base + init_noise * torch.rand_like(base)
                base = PrototypeMemory._normalize_static(base)

        return base

    @staticmethod
    def _normalize_static(assoc):
        input_size = assoc.size(-1)
        assoc = assoc.clamp_min(0.0)
        diag = torch.eye(input_size, dtype=assoc.dtype, device=assoc.device)
        assoc = assoc * (1.0 - diag)
        return assoc / assoc.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    def match(self,current_assoc):
        memory=self.memory
        if memory.dim() == 3:
            return memory.unsqueeze(0), None
        distance = torch.abs(
            current_assoc.unsqueeze(1) - memory.unsqueeze(0)
        ).mean(dim=(2, 3, 4))

        weights = torch.softmax(
            -distance / max(self.temperature, 1e-6),
            dim=1,
        )

        if self.hard_match:
            proto_idx = distance.argmin(dim=1)
            weights = torch.nn.functional.one_hot(
                proto_idx, num_classes=memory.size(0)
            ).to(dtype=current_assoc.dtype)

        matched = torch.einsum("bk,khnm->bhnm", weights, memory)
        return matched, weights
    @torch.no_grad()
    def update(self, current_assoc, weights) -> None:
        if self.momentum is None or not self.training:
            return

        memory = self.memory
        momentum = self.momentum

        if memory.dim() == 3:
            updated = momentum * memory + (1.0 - momentum) * current_assoc.mean(dim=0)
            self.memory.copy_(self._normalize_static(updated))
            self.update_count.add_(1)
            return

        if weights is None:
            raise ValueError("Prototype update requires matching weights.")

        updated = memory.clone()
        for proto_idx in range(memory.size(0)):
            proto_weights = weights[:, proto_idx]
            mass = proto_weights.sum()
            if mass <= 1e-6:
                continue

            batch_proto = (
                                  current_assoc * proto_weights[:, None, None, None]
                          ).sum(dim=0) / mass

            updated[proto_idx] = (
                    momentum * memory[proto_idx]
                    + (1.0 - momentum) * batch_proto
            )

        self.memory.copy_(self._normalize_static(updated))
        self.update_count.add_(1)

class StateDetector(nn.Module):
    def __init__(self, input_size: int, num_heads: int, detector_size: int, prototype_memory):
        super().__init__()
        self.prototype_memory = prototype_memory
        self.mlp = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    def forward(self, current_assoc):
        normalized_assoc = self.prototype_memory._normalize_static(current_assoc)
        matched_assoc, weights = self.prototype_memory.match(normalized_assoc)
        state_dev = torch.abs(normalized_assoc - matched_assoc)

        self.prototype_memory.update(normalized_assoc, weights)

        q_state = state_dev.sum(dim=-2)
        q_state_bar = self.mlp(q_state.flatten(1)).reshape_as(q_state)

        return state_dev, q_state, q_state_bar, weights
class ValueDetector(nn.Module):
    def __init__(self, input_size: int, patch_size: int, hidden_size: int):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size

        self.mlp = nn.Sequential(
            nn.Linear(input_size * patch_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size * patch_size),
        )

    def forward(self, patches):
        prev_patch = patches[:, 0].reshape(patches.size(0), -1)
        next_patch = patches[:, 1]

        value_pred = self.mlp(prev_patch).reshape_as(next_patch)
        value_distance = torch.abs(value_pred - next_patch).mean(dim=(1, 2))

        return value_pred, value_distance
class SARADRecur(nn.Module):
    def __init__(self,input_size,window_size,model_size,num_layers,num_heads,num_patches,detector_size,dropout
                 ,value_hidden_size,memory_size,temperature,momentum,init_noise,hard_match):
        super().__init__()
        if num_patches !=2:
            raise ValueError("num_patches must be 2")
        if window_size % num_patches !=0:
            raise ValueError("window_size must be divisible by num_patches")
        patch_size = window_size // num_patches
        feedforward_size = 4 * model_size
        self.input_size = input_size
        self.window_size = window_size
        self.model_size = model_size
        self.num_heads = num_heads
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)

        self.encoders = nn.ModuleList([
            SpatialEncoder(
                input_size=input_size,
                model_size=model_size,
                feedforward_size=feedforward_size,
                num_heads=num_heads,
                dropout=dropout,
                bias=True,
                is_diagonal_masked=False,
            )
            for _ in range(num_layers)
        ])

        self.decoder = Decoder(patch_size, model_size)
        self.unpatching = Unpatching()
        self.transition_detector = TransitionDetector(
            input_size=input_size,
            num_heads=num_heads,
            detector_size=detector_size,
        )
        self.prototype_memory = PrototypeMemory(
            input_size=input_size,
            num_heads=num_heads,
            memory_size=memory_size,
            temperature=temperature,
            momentum=momentum,
            ignore_self_assoc=True,
            init_noise=init_noise,
            hard_match=hard_match,
        )

        self.state_detector = StateDetector(
            input_size=input_size,
            num_heads=num_heads,
            detector_size=detector_size,
            prototype_memory=self.prototype_memory,
        )
        self.value_detector = ValueDetector(
            input_size=input_size,
            patch_size=patch_size,
            hidden_size=value_hidden_size,
        )
    def forward(self,x):
        patches=self.patching(x)
        z=self.embedding(patches)
        assoc_layers = []
        for encoder in self.encoders:
            z, assoc = encoder(z, None)
            assoc_layers.append(assoc)
        assoc_all = torch.stack(assoc_layers, dim=1)

        decoded_patches = self.decoder(z)
        x_hat = self.unpatching(decoded_patches)

        transition_assoc, q_trans, q_trans_bar = self.transition_detector(assoc_all)

        current_assoc = assoc_all.detach()[:, -1].mean(dim=1)
        state_dev, q_state, q_state_bar, proto_weights = self.state_detector(current_assoc)

        value_pred, value_distance = self.value_detector(patches)

        return {
            "input": x,
            "patches": patches,
            "encoded_tokens": z,
            "assoc_all": assoc_all,
            "decoded_patches": decoded_patches,
            "x_hat": x_hat,
            "transition_assoc": transition_assoc,
            "q_trans": q_trans,
            "q_trans_bar": q_trans_bar,
            "current_assoc": current_assoc,
            "state_dev": state_dev,
            "q_state": q_state,
            "q_state_bar": q_state_bar,
            "proto_weights": proto_weights,
            "value_pred": value_pred,
            "value_distance": value_distance,
        }

