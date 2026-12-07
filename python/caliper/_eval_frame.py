"""Encode one instrument evaluation in the existing float32 tensor transport."""

import json
import math

from ._wire_dataview import MAX_PAYLOAD_BYTES
from ._wire_frame import LIMIT_MAX_EXTENT, MAX_META_BYTES


def pack_evaluation(eval_id, step, tensors, *, single=False, parent=None):
    """Return an identified frame with the original shapes and exact float32 values.

    The first float is the JSON byte count. Each following float encodes one
    byte of the JSON header. Tensor values follow in header order. The transport
    rectangle may end with zero padding.
    """
    import torch

    header = {
        "format": "instrument_eval/1",
        "id": eval_id,
        "step": -1 if step is None else step,
        "single": single,
        "views": [[role, list(tensor.shape)] for role, tensor in tensors],
    }
    if parent is not None:
        header["parent"] = parent
    metadata = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode()
    if len(metadata) > MAX_META_BYTES:
        raise ValueError("The evaluation metadata exceeds the transport limit.")

    metadata_values = 1 + len(metadata)
    extent = metadata_values + sum(tensor.numel() for _, tensor in tensors)
    width = min(extent, LIMIT_MAX_EXTENT)
    height = math.ceil(extent / width)
    if height > LIMIT_MAX_EXTENT or height * width * 4 > MAX_PAYLOAD_BYTES:
        raise ValueError("The evaluation tensors exceed the transport limit.")

    frame = torch.zeros((height, width), dtype=torch.float32)
    values = frame.flatten()
    values[0] = len(metadata)
    values[1:metadata_values] = torch.tensor(list(metadata), dtype=torch.float32)
    offset = metadata_values
    for _, tensor in tensors:
        end = offset + tensor.numel()
        values[offset:end].copy_(tensor.detach().reshape(-1))
        offset = end
    return frame
