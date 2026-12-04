"""Flash-Next single-layer MTP conditioning and joint training on packed samples."""

from importlib import import_module

import pytest
import torch
from torch.nn import functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.models.qwen4_exp.model import TurboQwen4ExpForConditionalGeneration
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

from .test_model import _patch_cpu_qsa, _small_config


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    _patch_cpu_qsa(monkeypatch)
    torch.manual_seed(27)
    config = _small_config()
    config.text_config.num_hidden_layers = 1
    config.text_config.layer_types = ["full_attention"]
    config.text_config.ple_layer_ids = []
    config.text_config.mtp_num_hidden_layers = 1
    config._attn_implementation = "sdpa"
    return TurboQwen4ExpForConditionalGeneration(config).train()


def _batch():
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    text = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5])
    height = torch.tensor([0, 1, 1, 2, 0, 1, 2, 2, 3, 4])
    width = torch.tensor([0, 1, 2, 2, 0, 1, 2, 3, 3, 4])
    return {
        "input_ids": torch.arange(3, 13).view(1, -1),
        "position_ids": torch.stack([text, text, height, width]).unsqueeze(1),
        "cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": 6, "max_length_k": 6,
    }


def test_packed_next_embedding_and_rotary_positions(model):
    batch = _batch()
    embeddings = torch.randn(1, 10, model.config.text_config.hidden_size)
    shifted, rotary = [], []

    def record_rotary(_module, _args, kwargs):
        rotary.append(kwargs["position_embeddings"])

    with (
        model.mtp.pre_fc_norm_embedding.register_forward_pre_hook(lambda _m, args: shifted.append(args[0])),
        model.model.language_model.layers[0].register_forward_pre_hook(record_rotary, with_kwargs=True),
        model.mtp.layers[0].register_forward_pre_hook(record_rotary, with_kwargs=True),
    ):
        model(**batch, inputs_embeds=embeddings, use_cache=False)
    next_embeds = F.pad(embeddings[:, 1:], (0, 0, 0, 1))
    next_embeds[:, 3] = 0  # Last position of the first packed sample.
    torch.testing.assert_close(shifted[0], next_embeds)
    torch.testing.assert_close(rotary[1], rotary[0])


@pytest.mark.parametrize("chunked", [False, True], ids=["regular", "chunked"])
def test_packed_joint_loss_and_gradients(model, chunked):
    batch = _batch()
    labels = batch["input_ids"].clone()
    labels[0, 7] = -100
    main, draft, targets = [], [], []
    for start, stop in ((0, 4), (4, 10)):
        length = stop - start
        cu = torch.tensor([0, length], dtype=torch.int32)
        out = model(input_ids=batch["input_ids"][:, start:stop], position_ids=batch["position_ids"][..., start:stop],
                    cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=length, max_length_k=length, use_cache=False)
        main.append(out.logits[0, :-1])
        draft.append(out.mtp_logits[0][0, :-2])
        targets.append(labels[0, start:stop])
    main_ce = F.cross_entropy(torch.cat(main), torch.cat([sample[1:] for sample in targets]))
    draft_ce = F.cross_entropy(torch.cat(draft), torch.cat([sample[2:] for sample in targets]))
    expected = main_ce + 0.2 * draft_ce
    parameters = (model.model.language_model.layers[0].self_attn.q_proj.weight, model.mtp.fc_hidden.weight)
    auxiliary_grads = torch.autograd.grad(draft_ce, parameters, retain_graph=True)
    assert all(grad.norm() > 0 for grad in auxiliary_grads)
    expected_grads = torch.autograd.grad(expected, parameters)

    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.rank = 0
    backend.config = EngineConfig.from_dict({
        "mtp": {"enabled": True, "loss_scaling_factor": 0.2},
        "loss_chunk": {"enabled": chunked, "chunk_size": 3},
    })
    backend.get_sp_info = lambda: {"sp_size": 1, "sp_rank": 0, "sp_group": None}
    loss, outputs = backend.compute_loss(model, {**batch, "labels": labels}, return_outputs=True)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(outputs.main_loss, main_ce)
    torch.testing.assert_close(outputs.mtp_loss, [draft_ce])
    loss.backward()
    for parameter, expected_grad in zip(parameters, expected_grads, strict=True):
        torch.testing.assert_close(parameter.grad, expected_grad, atol=1e-6, rtol=1e-5)
