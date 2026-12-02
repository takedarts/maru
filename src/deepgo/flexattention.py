from typing import Tuple

import torch
from torch.fx import GraphModule, Node
from torch.nn.attention.flex_attention import flex_attention

# SDPA operator targeted by the rewrite
SDPA_TARGETS = (
    torch.ops.aten.scaled_dot_product_attention.default,
)


def flex_additive_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor,
) -> torch.Tensor:
    '''Attention that adds the SDPA additive mask through FlexAttention's score_mod.
    As with the SDPA additive mask, the mask is added to the scaled scores before softmax.
    Args:
        query (torch.Tensor): Query of shape [B, H, L, D]
        key (torch.Tensor): Key of shape [B, H, L, D]
        value (torch.Tensor): Value of shape [B, H, L, D]
        attn_mask (torch.Tensor): Floating-point additive mask of shape [B, 1, 1, L] (or B=1)
    Returns:
        torch.Tensor: Attention output of shape [B, H, L, D]
    '''
    # Extract the mask shared by heads and queries as an additive value per key position
    # Expand a mask with batch dimension 1 to the batch size of the query
    bias = attn_mask[:, 0, 0, :].expand(query.shape[0], -1)

    def score_mod(
        score: torch.Tensor, b: torch.Tensor, h: torch.Tensor,
        q_idx: torch.Tensor, kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        '''Adds the additive mask value of the key position to the score.
        Args:
            score (torch.Tensor): Scaled attention score
            b (torch.Tensor): Batch index
            h (torch.Tensor): Head index
            q_idx (torch.Tensor): Query position
            kv_idx (torch.Tensor): Key position
        Returns:
            torch.Tensor: Attention score with the mask value added
        '''
        return score + bias[b, kv_idx]

    # No auxiliary outputs are requested, so FlexAttention returns only the attention output
    output = flex_attention(query, key, value, score_mod=score_mod)
    assert isinstance(output, torch.Tensor)

    return output


def _get_shape(node: object) -> Tuple[object, ...] | None:
    '''Returns the tensor shape recorded on a graph node.
    Args:
        node (object): Graph node, or an argument that is not a node
    Returns:
        Tuple[object, ...] | None: Tensor shape, or None if unavailable
    '''
    # Return the shape only if the value recorded during tracing is a tensor
    value = node.meta.get('val') if isinstance(node, Node) else None

    if not isinstance(value, torch.Tensor):
        return None

    return tuple(value.shape)


def _get_sdpa_arguments(node: Node) -> Tuple[Node, Node, Node, Node] | None:
    '''Returns the query, key, value and mask if the node is a rewritable SDPA node.
    Args:
        node (Node): Graph node
    Returns:
        Tuple[Node, Node, Node, Node] | None: Arguments if rewritable, otherwise None
    '''
    # Skip operators other than SDPA
    if node.op != 'call_function' or node.target not in SDPA_TARGETS:
        return None

    # Extract the SDPA arguments from positional and keyword arguments
    args = list(node.args)
    query, key, value = args[:3]
    attn_mask = node.kwargs.get('attn_mask', args[3] if len(args) > 3 else None)
    dropout_p = node.kwargs.get('dropout_p', args[4] if len(args) > 4 else 0.0)
    is_causal = node.kwargs.get('is_causal', args[5] if len(args) > 5 else False)

    # Skip calls without a mask or with dropout, causal mask, explicit scale or GQA
    if (not isinstance(attn_mask, Node) or dropout_p != 0.0 or is_causal
            or node.kwargs.get('scale') is not None or node.kwargs.get('enable_gqa', False)
            or len(args) > 6):
        return None

    # Target only floating-point additive masks shared across heads and query positions
    mask_value = attn_mask.meta.get('val')
    mask_shape = _get_shape(attn_mask)
    query_shape = _get_shape(query)

    if (not isinstance(mask_value, torch.Tensor) or not mask_value.is_floating_point()
            or mask_shape is None or query_shape is None
            or len(mask_shape) != 4 or len(query_shape) != 4
            or mask_shape[1] != 1 or mask_shape[2] != 1
            or mask_shape[3] != query_shape[2]):
        return None

    # Ensure the query, key and value are graph nodes
    if not all(isinstance(n, Node) for n in (query, key, value)):
        return None

    return query, key, value, attn_mask  # type: ignore[return-value]


def rewrite_sdpa_to_flex(module: GraphModule) -> int:
    '''Replaces SDPA nodes with additive masks by calls to the FlexAttention version.
    SDPA nodes that do not meet the conditions are left unchanged.
    Args:
        module (GraphModule): Model obtained from ExportedProgram.module()
    Returns:
        int: Number of replaced nodes
    '''
    count = 0

    for node in list(module.graph.nodes):
        # Leave SDPA nodes that do not meet the conditions unchanged
        arguments = _get_sdpa_arguments(node)

        if arguments is None:
            continue

        # Add a node calling the FlexAttention version with the same arguments and swap it in
        with module.graph.inserting_after(node):
            new_node = module.graph.call_function(flex_additive_attention, arguments)

        new_node.meta.update(node.meta)
        node.replace_all_uses_with(new_node)
        module.graph.erase_node(node)
        count += 1

    # Check the rewritten graph and regenerate its code
    module.graph.lint()
    module.recompile()

    return count
