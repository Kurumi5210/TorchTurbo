"""Flash-Next MTP checkpoint layout, teacher forcing, and gradient isolation."""

import copy
import os
import sys
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.config import EngineConfig
from torchturbo.models.qwen4_exp.model import TurboQwen4ExpForConditionalGeneration
from torchturbo.models.qwen4_exp.mtp import Qwen4ExpMultiTokenPredictor
from torchturbo.models.qwen4_exp.parallel_plan import get_parallel_plan
from torchturbo.ops import get_or_create_ops
from torchturbo.runtime.cpu import CpuRuntime

from .test_model import _cpu_qsa_varlen_attention, _patch_cpu_qsa, _small_config


def _config(enabled=True):
    config = _small_config()
    config.text_config.num_hidden_layers = 1
    config.text_config.layer_types = ["full_attention"]
    config.text_config.ple_layer_ids = []
    config.text_config.mtp_num_hidden_layers = int(enabled)
    config._attn_implementation = "sdpa"
    return config


def _backend(chunked: bool, scale: float = 0.1, detach_heads: bool = False):
    backend = FSDP2Backend.__new__(FSDP2Backend)
    backend.rank = 0
    backend.config = EngineConfig.from_dict(
        {
            "loss_chunk": {"enabled": chunked, "chunk_size": 4},
            "mtp": {"enabled": True, "loss_scaling_factor": scale, "detach_heads": detach_heads},
        }
    )
    backend.get_sp_info = lambda: {"sp_size": 1, "sp_group": None, "sp_rank": 0}
    return backend


@pytest.fixture
def cpu_qsa(monkeypatch):
    monkeypatch.setattr(import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    _patch_cpu_qsa(monkeypatch)


def _batch():
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]])
    cu = torch.tensor([0, 5, 12], dtype=torch.int32)
    return {
        "input_ids": torch.arange(12).view(1, -1) + 3,
        "labels": torch.tensor([[-100, 4, 5, -100, 7, -100, 9, 10, -100, 12, 13, 14]]),
        "position_ids": positions.unsqueeze(0).expand(3, -1, -1),
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": 7,
        "max_length_k": 7,
        "use_cache": False,
    }


def test_checkpoint_layout_and_shared_embeddings():
    model = TurboQwen4ExpForConditionalGeneration(_config())
    keys = {key: value for key, value in model.state_dict().items() if key.startswith("mtp.")}
    assert len(keys) == 31
    assert keys["mtp.pre_fc_norm_hidden.weight"].shape == (256,)
    assert keys["mtp.fc_hidden.weight"].shape == (64, 64)
    assert not any("embed_tokens" in key or "lm_head" in key or ".ple." in key for key in keys)
    restored = TurboQwen4ExpForConditionalGeneration(_config())
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.config.num_nextn_predict_layers == 1
    assert get_parallel_plan().plan["mtp.layers.*"].activation_checkpoint
    assert "mtp.layers.*.mlp" in get_parallel_plan().plan


def test_existing_engine_switch_controls_construction():
    for enabled in (False, True):
        config = _config()
        engine = EngineConfig()
        engine.mtp.enabled = enabled
        with TurboQwen4ExpForConditionalGeneration.init_context(config, engine), torch.device("meta"):
            # CPU CI checks construction and does not load flash-attention binaries.
            config._attn_implementation = "sdpa"
            model = TurboQwen4ExpForConditionalGeneration(config)
        assert (model.mtp is not None) is enabled
        assert config.text_config.mtp_num_hidden_layers == int(enabled)


def test_flash_next_mtp_shapes_match_checkpoint_header():
    # Metadata from the original Qwen3.8-Flash-Next safetensors headers.
    config = _config().text_config
    config.hidden_size, config.hc_count, config.hc_lowrank = 2560, 4, 320
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 24, 2, 256
    config.num_experts, config.num_experts_per_tok = 512, 10
    config.moe_intermediate_size = config.shared_expert_intermediate_size = 640
    config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim = 4, 1, 128
    with torch.device("meta"):
        predictor = Qwen4ExpMultiTokenPredictor(config)

    expected = {
        "fc_embedding.weight": (2560, 2560),
        "fc_hidden.weight": (2560, 2560),
        "pre_fc_norm_embedding.weight": (2560,),
        "pre_fc_norm_hidden.weight": (10240,),
        "layers.0.self_attn.indexer.index_qk_proj.weight": (640, 2560),
        "layers.0.self_attn.indexer.k_layernorm.weight": (128,),
        "layers.0.self_attn.indexer.q_layernorm.weight": (128,),
        "layers.0.self_attn.q_norm.weight": (256,),
        "layers.0.self_attn.k_norm.weight": (256,),
        "layers.0.self_attn.q_proj.weight": (12288, 2560),
        "layers.0.self_attn.k_proj.weight": (512, 2560),
        "layers.0.self_attn.v_proj.weight": (512, 2560),
        "layers.0.self_attn.o_proj.weight": (2560, 6144),
        "layers.0.mlp.gate.weight": (512, 2560),
        "layers.0.mlp.experts.gate_up_proj": (512, 1280, 2560),
        "layers.0.mlp.experts.down_proj": (512, 2560, 640),
        "layers.0.mlp.shared_expert.gate_proj.weight": (640, 2560),
        "layers.0.mlp.shared_expert.up_proj.weight": (640, 2560),
        "layers.0.mlp.shared_expert.down_proj.weight": (2560, 640),
        "layers.0.mlp.shared_expert_gate.weight": (1, 2560),
    }
    for prefix in (
        "hyper_connection_mixer",
        "layers.0.attn_hyper_connection",
        "layers.0.mlp_hyper_connection",
    ):
        expected[f"{prefix}.hc_norm.weight"] = (10240,)
        expected[f"{prefix}.input_mix_weight_down.weight"] = (320, 10240)
        expected[f"{prefix}.input_mix_weight_up.weight"] = (10240, 320)
    for prefix in ("layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection"):
        expected[f"{prefix}.block_inject_weight.weight"] = (4, 10240)
    assert {k: tuple(t.shape) for k, t in predictor.state_dict().items()} == expected


def test_fusion_matches_independent_full_width_norm_and_gradients():
    # SGLang 6fa3c250, qwen4_exp_mtp.py::_fuse_residual_linear_shared:
    # normalize across all HC channels, project each stream, broadcast the token projection.
    torch.manual_seed(17)
    module = Qwen4ExpMultiTokenPredictor(_config().text_config)
    hidden = torch.randn(1, 9, 256, requires_grad=True)
    embeddings = torch.randn(1, 9, 64, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_embeddings = embeddings.detach().clone().requires_grad_()
    reference = copy.deepcopy(module)

    def norm(value, weight):
        value = value.float()
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * (1 + weight.float())

    expected = F.linear(
        norm(reference_hidden, reference.pre_fc_norm_hidden.weight).view(1, 9, 4, 64),
        reference.fc_hidden.weight,
    )
    expected = expected + F.linear(
        norm(reference_embeddings, reference.pre_fc_norm_embedding.weight), reference.fc_embedding.weight
    ).unsqueeze(-2)
    expected = expected.flatten(-2)
    actual = module.fuse_inputs(hidden, embeddings)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    actual.backward(probe)
    expected.backward(probe)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad)
    torch.testing.assert_close(embeddings.grad, reference_embeddings.grad)
    for name in (
        "fc_hidden.weight",
        "fc_embedding.weight",
        "pre_fc_norm_hidden.weight",
        "pre_fc_norm_embedding.weight",
    ):
        torch.testing.assert_close(module.get_parameter(name).grad, reference.get_parameter(name).grad)


def _packed_ce(logits, labels, cu_seq_lens, shift):
    # Compute each sample's CE independently so a future label never crosses a pack boundary.
    logit_rows = []
    target_rows = []
    for start, stop in zip(cu_seq_lens[:-1].tolist(), cu_seq_lens[1:].tolist()):
        logit_rows.append(logits[:, start : stop - shift].reshape(-1, logits.size(-1)))
        target_rows.append(labels[:, start + shift : stop].reshape(-1))
    return F.cross_entropy(torch.cat(logit_rows), torch.cat(target_rows))


@pytest.mark.parametrize("chunked", [False, True], ids=["regular", "chunked"])
@pytest.mark.parametrize(
    "scale,detach_heads", [(0.0, False), (0.1, False), (0.1, True)], ids=["main-only", "joint", "isolated"]
)
def test_training_loss_and_gradients(cpu_qsa, chunked, scale, detach_heads):
    torch.manual_seed(7)
    model = TurboQwen4ExpForConditionalGeneration(_config()).train()
    batch = _batch()
    labels = batch.pop("labels")
    reference = model(**batch)
    main_ce = _packed_ce(reference.logits, labels, batch["cu_seq_lens_q"], 1)
    draft_ce = _packed_ce(reference.mtp_logits[0], labels, batch["cu_seq_lens_q"], 2)
    total = main_ce + scale * draft_ce
    main_params = {n: p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("mtp.")}
    draft_params = {n: p for n, p in model.named_parameters() if p.requires_grad and n.startswith("mtp.")}
    if detach_heads:
        main_grads = torch.autograd.grad(
            main_ce, tuple(main_params.values()), allow_unused=True, retain_graph=True
        )
        draft_grads = torch.autograd.grad(scale * draft_ce, tuple(draft_params.values()), allow_unused=True)
        expected = dict(zip(main_params, main_grads)) | dict(zip(draft_params, draft_grads))
    else:
        parameters = main_params | draft_params
        grads = torch.autograd.grad(
            total if scale else main_ce, tuple(parameters.values()), allow_unused=True
        )
        expected = dict(zip(parameters, grads))

    loss, outputs = _backend(chunked, scale, detach_heads).compute_loss(model, _batch(), return_outputs=True)
    torch.testing.assert_close(loss, total.detach())
    torch.testing.assert_close(outputs.main_loss, main_ce.detach())
    torch.testing.assert_close(outputs.mtp_loss, [draft_ce.detach()])
    assert all(not value.requires_grad for value in [outputs.main_loss, *outputs.mtp_loss])
    loss.backward()
    for name, param in (main_params | draft_params).items():
        grad = expected[name]
        if grad is None:
            assert param.grad is None or param.grad.count_nonzero() == 0, name
        else:
            torch.testing.assert_close(param.grad, grad, atol=1e-6, rtol=1e-5, msg=name)
    assert model.model.language_model.embed_tokens.weight.grad.abs().sum() > 0
    assert model.lm_head.weight.grad.abs().sum() > 0
    if scale:
        assert model.mtp.fc_embedding.weight.grad.abs().sum() > 0
        assert model.mtp.fc_hidden.weight.grad.abs().sum() > 0


def test_packing_and_global_embedding_shift(cpu_qsa):
    torch.manual_seed(3)
    model = TurboQwen4ExpForConditionalGeneration(_config()).train()
    batch = _batch()
    batch.pop("labels")
    embeds = torch.randn(1, 12, 64, requires_grad=True)
    seen = []
    handle = model.mtp.pre_fc_norm_embedding.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().clone())
    )
    packed = model(**batch, inputs_embeds=embeds)
    expected_embeds = F.pad(embeds[:, 1:], (0, 0, 0, 1)).detach().clone()
    expected_embeds[:, [4, 11]] = 0
    torch.testing.assert_close(seen[0], expected_embeds)
    handle.remove()
    for start, stop in ((0, 5), (5, 12)):
        cu = torch.tensor([0, stop - start], dtype=torch.int32)
        independent = model(
            input_ids=batch["input_ids"][:, start:stop],
            inputs_embeds=embeds[:, start:stop],
            position_ids=batch["position_ids"][..., start:stop],
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            use_cache=False,
        )
        torch.testing.assert_close(packed.logits[:, start:stop], independent.logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            packed.mtp_logits[0][:, start : stop - 1], independent.mtp_logits[0][:, :-1], atol=1e-6, rtol=1e-5
        )
    packed.mtp_logits[0].square().sum().backward()
    assert embeds.grad is not None and torch.isfinite(embeds.grad).all()
    model.eval()
    assert model(**batch).mtp_logits is None


@pytest.mark.parametrize("with_text_row", [False, True])
def test_mrope_coordinates_stay_at_the_target_hidden_position(cpu_qsa, with_text_row):
    model = TurboQwen4ExpForConditionalGeneration(_config()).train()
    batch = _batch()
    batch.pop("labels")
    positions = batch["position_ids"].clone()
    positions[1, :, 1:4] = torch.tensor([2, 2, 3])
    positions[2, :, 1:4] = torch.tensor([3, 4, 3])
    batch["position_ids"] = torch.cat([positions[:1], positions]) if with_text_row else positions
    seen = []
    model.mtp.rotary_emb.register_forward_pre_hook(lambda module, args: seen.append(args[1].clone()))
    model(**batch)
    # SGLang shifts token IDs and media embeddings during prefill and keeps
    # the positions of the target hidden states at their original rows.
    torch.testing.assert_close(seen[0], positions)


def test_unpacked_mrope_time_axis_does_not_split_mtp_attention(cpu_qsa):
    torch.manual_seed(8)
    model = TurboQwen4ExpForConditionalGeneration(_config()).train()
    ids = torch.arange(12).view(1, -1) + 4
    mrope = torch.tensor([
        [0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8],
        [0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    ]).unsqueeze(1)
    text = torch.arange(ids.size(-1)).view(1, 1, -1)
    with torch.no_grad():
        three_axes = model(input_ids=ids, position_ids=mrope, use_cache=False)
        four_axes = model(input_ids=ids, position_ids=torch.cat((text, mrope)), use_cache=False)
    torch.testing.assert_close(three_axes.logits, four_axes.logits)
    torch.testing.assert_close(three_axes.mtp_logits[0], four_axes.mtp_logits[0])


def test_mtp_targets_shift_twice_without_crossing_samples():
    batch = _batch()
    predictions = [torch.empty(1, 12, 256), torch.empty(1, 12, 256)]
    shifted, _, _ = FSDP2Backend._prepare_loss_labels(
        predictions,
        batch["labels"],
        sp_size=1,
        sp_group=None,
        sp_rank=0,
        num_items_in_batch=None,
        cu_seq_lens=batch["cu_seq_lens_q"],
    )
    assert shifted[1].tolist() == [[5, -100, 7, -100, -100, 10, -100, 12, 13, 14, -100, -100]]


@pytest.mark.parametrize("modality", ["image", "video"])
def test_predictor_receives_fused_media_and_pre_collapse_hc(cpu_qsa, modality):
    torch.manual_seed(27)
    config = _config()
    config.image_token_id, config.video_token_id = 20, 22
    config.vision_start_token_id, config.vision_end_token_id = 19, 21
    model = TurboQwen4ExpForConditionalGeneration(config).train()
    token = config.image_token_id if modality == "image" else config.video_token_id
    # Qwen serializes the video frames as separate vision spans.
    tokens = [3, 19, token, token, 21, 4] if modality == "image" else [3, 19, token, 21, 19, token, 21, 4]
    ids = torch.tensor([tokens])
    grid = [1, 2, 4] if modality == "image" else [2, 2, 2]
    media = {
        "pixel_values" if modality == "image" else "pixel_values_videos": torch.randn(8, 1536),
        f"{modality}_grid_thw": torch.tensor([grid]),
    }
    vision, backbone, draft_input, shifted = [], [], [], []
    model.model.visual.register_forward_hook(
        lambda _module, _args, out: vision.append(out.pooler_output.clone())
    )
    model.model.language_model.hyper_connection_mixer.register_forward_pre_hook(
        lambda _module, args: backbone.append(args[0])
    )
    model.mtp.register_forward_pre_hook(lambda _module, args: draft_input.append(args[0]))
    model.mtp.pre_fc_norm_embedding.register_forward_pre_hook(lambda _module, args: shifted.append(args[0]))
    mm_token_types = ids.eq(token).int() * (1 if modality == "image" else 2)
    out = model(input_ids=ids, mm_token_type_ids=mm_token_types, **media, use_cache=False)
    media_rows = ids[0].eq(token).nonzero().flatten()
    torch.testing.assert_close(shifted[0][0, media_rows - 1], vision[0])
    torch.testing.assert_close(draft_input[0], backbone[0])
    assert draft_input[0].shape == (
        1,
        ids.shape[1],
        config.text_config.hc_count * config.text_config.hidden_size,
    )
    out.mtp_logits[0].square().mean().backward()
    assert model.model.visual.patch_embed.proj.weight.grad.abs().sum() > 0


def _check_sequence_parallel(rank, init_file):
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        import_module("torchturbo.ops.ops")._OPS = None
        get_or_create_ops(device_runtime=CpuRuntime())
        torch.manual_seed(31)
        model = TurboQwen4ExpForConditionalGeneration(_config()).train()
        reference = copy.deepcopy(model.mtp)
        model.on_parallelized({"sp": {"sp_group": dist.group.WORLD, "sp_size": 4, "sp_rank": rank}})
        hidden = torch.randn(1, 16, 256, requires_grad=True)
        embeds = torch.randn(1, 16, 64, requires_grad=True)
        local = slice(rank * 4, (rank + 1) * 4)
        local_hidden = hidden[:, local].detach().clone().requires_grad_()
        global_embeds = embeds.detach().clone().requires_grad_()
        positions = (
            torch.tensor([list(range(3)) + list(range(8)) + list(range(5))]).unsqueeze(0).expand(3, -1, -1)
        )
        cu = torch.tensor([0, 3, 11, 16], dtype=torch.int32)
        with patch("torchturbo.models.qwen4_exp.qsa.attention_forward", _cpu_qsa_varlen_attention):
            for detach_heads in (False, True):
                reference.zero_grad(set_to_none=True)
                model.mtp.zero_grad(set_to_none=True)
                for tensor in (hidden, embeds, local_hidden, global_embeds):
                    tensor.grad = None
                kwargs = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "mtp_detach_heads": detach_heads}
                expected = reference(hidden, embeds, positions, **kwargs)[0]
                actual = model.mtp(local_hidden, global_embeds, positions, **kwargs)[0]
                torch.testing.assert_close(actual, expected[:, local], atol=1e-6, rtol=1e-5)
                probe = torch.randn_like(expected)
                expected.backward(probe)
                actual.backward(probe[:, local])

                if detach_heads:
                    assert all(t.grad is None for t in (hidden, embeds, local_hidden, global_embeds))
                else:
                    torch.testing.assert_close(local_hidden.grad, hidden.grad[:, local], atol=2e-6, rtol=2e-5)
                    dist.all_reduce(global_embeds.grad)
                    torch.testing.assert_close(global_embeds.grad, embeds.grad, atol=2e-6, rtol=2e-5)
                assert model.mtp.fc_embedding.weight.grad.norm() > 0
                for name, parameter in model.mtp.named_parameters():
                    target = reference.get_parameter(name).grad
                    if target is None:
                        assert parameter.grad is None
                    else:
                        dist.all_reduce(parameter.grad)
                        torch.testing.assert_close(parameter.grad, target, atol=2e-6, rtol=2e-5, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="requires Gloo")
def test_sp4_outputs_and_gradients_cross_packed_boundaries(tmp_path):
    mp.spawn(_check_sequence_parallel, args=(str(tmp_path / "mtp-sp"),), nprocs=4, join=True)
