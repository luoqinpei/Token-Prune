"""Query-guided early pruning for the native Transformers InternVL3 model."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import InternVLForConditionalGeneration
from transformers.cache_utils import Cache


@dataclass(frozen=True)
class Policy:
    drop: float
    guided: bool = True
    aggregate: bool = True
    structured: bool = True

    def __post_init__(self):
        if not 0 <= self.drop < 1:
            raise ValueError("drop is the fraction removed before the LLM, in [0, 1)")

    def counts(self, groups: int) -> tuple[int, int, int]:
        # Round cumulative targets, not each successive reduction.
        first, second, last = (
            round(groups * (1 - self.drop) ** (stage / 3)) for stage in (1, 2, 3)
        )
        last -= int(self.aggregate and self.drop > 0)
        if last < 1:
            raise ValueError("The requested budget leaves no spatial group")
        return first, second, last


BASELINE = Policy(0)
TRAINING = Policy(1 - 0.75**3)


@torch.no_grad()
def initialize_reverse(reverse: nn.Linear, original: nn.Linear) -> None:
    weight = original.weight.float()
    if original.in_features == original.out_features:
        inverse, info = torch.linalg.inv_ex(weight)
        if info.item() != 0:
            inverse = torch.linalg.pinv(weight)
    else:
        inverse = torch.linalg.pinv(weight)
    reverse.weight.copy_(inverse)
    reverse.bias.copy_(-(inverse @ original.bias.float()))


class QueryAdapter(nn.Module):
    def __init__(self, projector: nn.Module, inverse: bool = True):
        super().__init__()
        first, second = projector.linear_1, projector.linear_2
        norm = projector.layer_norm
        self.undo_second = nn.Linear(second.out_features, second.in_features)
        self.undo_first = nn.Linear(first.out_features, first.in_features)
        self.norm = nn.LayerNorm(norm.normalized_shape, eps=norm.eps)
        self.to(device=first.weight.device, dtype=torch.float32)
        if inverse:
            initialize_reverse(self.undo_second, second)
            initialize_reverse(self.undo_first, first)
            with torch.no_grad():
                gamma = norm.weight.float()
                if (gamma == 0).any():
                    raise ValueError("Cannot invert a zero projector LayerNorm scale")
                self.norm.weight.copy_(gamma.reciprocal())
                self.norm.bias.copy_(-norm.bias.float() / gamma)

    def forward(self, embeddings: Tensor, mask: Tensor) -> Tensor:
        x = self.undo_second(embeddings.float())
        x = self.norm(self.undo_first(F.gelu(x)))
        # Undo the projector's 4D packing, then pool only real question tokens.
        x = x.unflatten(-1, (4, -1)).mean(dim=-2)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return pooled.unsqueeze(1).to(embeddings.dtype)


def select_groups(
    x: Tensor, attention: Tensor, ids: Tensor, keep: int, aggregate: bool, unit: int = 4
) -> tuple[Tensor, Tensor]:
    """Rank intact 2x2 groups, or singletons for the unstructured ablation."""
    tiles, groups = ids.shape
    row = attention[:, :, 0, 1:].float().mean(dim=1)
    scores = row[:, -unit * groups :].reshape(tiles, groups, unit).mean(dim=-1)
    top = scores.topk(keep, dim=1, sorted=False).indices.sort(dim=1).values
    patches = x[:, -unit * groups :].reshape(tiles, groups, -1)
    kept = patches.gather(1, top.unsqueeze(-1).expand(-1, -1, patches.size(-1)))
    prefix = x[:, :1]
    if aggregate:
        # Include the previous summary once; a retained patch must contribute zero.
        removed = torch.ones_like(scores).scatter_(1, top, 0)
        weight = removed.repeat_interleave(unit, dim=1)
        if row.size(1) != weight.size(1):
            weight = F.pad(weight, (1, 0), value=1)
        summary = torch.bmm((row * weight).unsqueeze(1), x[:, 1:].float())
        prefix = torch.cat((prefix, summary.to(x.dtype)), dim=1)
    out = torch.cat((prefix, kept.reshape(tiles, unit * keep, -1)), dim=1)
    return out, ids.gather(1, top)


@dataclass
class Batch:
    pixels: Tensor
    query_ids: Tensor
    query_mask: Tensor
    tile_owner: Tensor
    text_ids: Tensor
    # For each example: successive (number of text tokens, number of image tiles).
    layout: list[list[tuple[int, int]]]
    output_sizes: list[int]
    labels: Tensor | None

    def combine(self, text: Tensor, images: Tensor) -> tuple[Tensor, list[int]]:
        sequences = []
        t = v = 0
        for segments in self.layout:
            parts = []
            for words, tiles in segments:
                parts.append(text[t : t + words])
                if tiles:
                    parts.append(images[v : v + tiles].flatten(0, 1))
                t += words
                v += tiles
            sequences.append(torch.cat(parts))
        if v != len(images) or t != len(text):
            raise ValueError(
                "Prompt layout and number of text/image embeddings disagree"
            )
        # Right padding cannot influence earlier targets in a causal decoder.
        inputs = (
            sequences[0].unsqueeze(0)
            if len(sequences) == 1
            else pad_sequence(sequences, batch_first=True)
        )
        return inputs, [len(seq) for seq in sequences]


@dataclass
class Output:
    logits: Tensor
    visual_tokens: int
    cache: Cache | None


class QuietPrune(nn.Module):
    def __init__(
        self, backbone: InternVLForConditionalGeneration, inverse: bool = True
    ):
        super().__init__()
        config = backbone.config
        if (
            config.downsample_ratio != 0.5
            or config.vision_feature_layer != -1
            or config.vision_feature_select_strategy != "default"
            or config.vision_config._attn_implementation != "eager"
        ):
            raise ValueError(
                "Expected InternVL with 2x2 shuffle, final patch features and eager attention"
            )
        self.backbone = backbone.requires_grad_(False).eval()
        self.adapter = QueryAdapter(backbone.multi_modal_projector, inverse)
        depth = len(backbone.vision_tower.encoder.layer)
        self.stages = tuple(round(depth * i / 4) for i in (1, 2, 3))

    def encode_images(
        self, batch: Batch, policy: Policy
    ) -> tuple[Tensor, Tensor | None]:
        if policy.drop == 0:
            return self.backbone.get_image_features(batch.pixels), None

        tower = self.backbone.vision_tower
        x, (height, width) = tower.embeddings(batch.pixels)
        tiles, _, dim = x.shape
        if height % 2 or width % 2:
            raise ValueError("The patch grid must be divisible into 2x2 groups")
        if policy.guided:
            query = self.backbone.get_input_embeddings()(batch.query_ids)
            guide = self.adapter(query, batch.query_mask).index_select(
                0, batch.tile_owner
            )
        else:
            guide = x[:, :1]

        # Positions are already embedded. Use InternVL's exact intra-group order;
        # after pruning there is no longer a rectangular grid to pixel-shuffle.
        grid = x[:, 1:].reshape(tiles, height, width, dim)
        packed = self.backbone.model.pixel_shuffle(grid, scale_factor=0.5)
        x = torch.cat((guide, packed.reshape(tiles, -1, dim)), dim=1)
        groups = height * width // 4
        unit = 4 if policy.structured else 1
        ids = torch.arange(height * width // unit, device=x.device).expand(tiles, -1)
        schedule = dict(zip(self.stages, policy.counts(groups), strict=True))
        for i, layer in enumerate(tower.encoder.layer, start=1):
            if i not in schedule:
                x = layer(x)[0]
                continue
            # Fig. 4 places selection between the attention residual and the MLP.
            update, attention = layer.attention(
                layer.layernorm_before(x), output_attentions=True
            )
            x = x + layer.lambda_1 * update
            keep = schedule[i] * 4 // unit
            x, ids = select_groups(x, attention, ids, keep, policy.aggregate, unit)
            del attention
            x = x + layer.lambda_2 * layer.dropout(layer.mlp(layer.layernorm_after(x)))

        x = tower.layernorm(x)
        features = x[:, -unit * ids.size(1) :].reshape(tiles, -1, 4 * dim)
        if policy.aggregate:
            # One non-spatial state must occupy one full projector input.
            features = torch.cat((features, x[:, 1:2].repeat(1, 1, 4)), dim=1)
        return self.backbone.multi_modal_projector(features), ids

    def forward(self, batch: Batch, policy: Policy) -> Output:
        images, _ = self.encode_images(batch, policy)
        text = self.backbone.get_input_embeddings()(batch.text_ids)
        inputs, lengths = batch.combine(text, images)
        if inputs.size(1) > self.backbone.config.text_config.max_position_embeddings:
            raise ValueError(
                "The expanded image and text prompt exceeds the decoder context"
            )
        output = self.backbone.language_model(
            inputs_embeds=inputs, use_cache=batch.labels is None, return_dict=True
        )
        # Teacher and student prefixes differ. Align by the answer, not absolute index.
        states = torch.cat(
            [
                output.last_hidden_state[i, length - n : length]
                for i, (length, n) in enumerate(
                    zip(lengths, batch.output_sizes, strict=True)
                )
            ]
        )
        return Output(
            self.backbone.lm_head(states),
            images.size(0) * images.size(1),
            output.past_key_values,
        )


def distillation_loss(
    student: Tensor, teacher: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor]:
    student = student.float()
    kl = F.kl_div(
        student.log_softmax(dim=-1),
        teacher.detach().float().softmax(dim=-1),
        reduction="batchmean",
    )
    return kl, F.cross_entropy(student, labels)
