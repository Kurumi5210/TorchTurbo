"""Tests for the FSDP2 HF export config."""

import json
import os
from types import SimpleNamespace

os.environ.setdefault("TORCH_TURBO_DISABLE", "1")

import pytest
import torch.distributed as dist
from transformers import PretrainedConfig

from torchturbo.engine.backends.fsdp2.checkpoint.weight_saver import (
    ShardedParamManager,
    _sync_mtp_layer_count,
)
from torchturbo.engine.config import EngineConfig
from torchturbo.models.bailing_moe_v3_vl.configuration_bailing_moe_v3_vl import (
    BailingMoeV3VLConfig,
)
from torchturbo.models.base import TurboModel
from torchturbo.models.kimi_k25.configuration_kimi_k25 import KimiK25Config
from torchturbo.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
)
from torchturbo.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)


def _disable_mtp(config):
    """Apply the config changes of model construction with MTP disabled."""
    with TurboModel.init_context(config, EngineConfig()):
        pass


@pytest.mark.parametrize(
    ("make_config", "mtp_paths"),
    [
        (
            lambda: PretrainedConfig(num_nextn_predict_layers=2),
            [("num_nextn_predict_layers",)],
        ),
        (
            lambda: Qwen3_5MoeTextConfig(mtp_num_hidden_layers=2),
            [("mtp_num_hidden_layers",)],
        ),
        (
            lambda: Qwen3_5MoeConfig(text_config={"mtp_num_hidden_layers": 2}),
            [("text_config", "mtp_num_hidden_layers")],
        ),
        (
            lambda: Qwen4ExpTextConfig(mtp={"num_hidden_layers": 2}),
            [("mtp_num_hidden_layers",), ("mtp", "num_hidden_layers")],
        ),
        (
            lambda: BailingMoeV3VLConfig(text_config={"num_nextn_predict_layers": 2}),
            [
                ("text_config", "num_nextn_predict_layers"),
                ("llm_config", "num_nextn_predict_layers"),
            ],
        ),
    ],
    ids=["top_level", "mtp_num_hidden_layers", "text_config_alias", "qwen4_text", "text_and_llm_config"],
)
def test_disabled_mtp_updates_only_the_mtp_layer_count(tmp_path, make_config, mtp_paths):
    config = make_config()
    # Reverse the key order so the test also checks that it is preserved.
    source = dict(reversed(list(config.to_dict().items())))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(source))
    _disable_mtp(config)

    _sync_mtp_layer_count(config_path, config.to_dict())

    expected = json.loads(json.dumps(source))
    for *parents, key in mtp_paths:
        section = expected
        for parent in parents:
            section = section[parent]
        assert section[key] == 2
        section[key] = 0
    assert json.dumps(json.loads(config_path.read_text())) == json.dumps(expected)


@pytest.mark.parametrize(
    "source",
    [
        {"use_cache": True, "num_nextn_predict_layers": 0, "model_type": "test"},
        {"use_cache": True, "model_type": "test"},
    ],
    ids=["matching_count", "no_mtp_field"],
)
def test_unchanged_mtp_layer_count_keeps_the_source_bytes(tmp_path, source):
    config_path = tmp_path / "config.json"
    # Non-default formatting, so any rewrite would change the bytes.
    config_path.write_text(json.dumps(source, separators=(",", ":")))
    original = config_path.read_bytes()
    runtime_config = {"model_type": "test", "num_nextn_predict_layers": 0, "use_cache": False}

    _sync_mtp_layer_count(config_path, runtime_config)

    assert config_path.read_bytes() == original


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
@pytest.mark.parametrize("flat_alias", [False, True], ids=["nested_only", "both_counts"])
def test_flash_next_exports_the_counts_declared_in_the_source(tmp_path, flat_alias, enabled):
    text = {"mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000}}
    if flat_alias:
        text["mtp_num_hidden_layers"] = 1
    source = {"model_type": "qwen4_exp", "text_config": text, "use_cache": True}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(source, separators=(",", ":")))
    original = config_path.read_bytes()
    config = Qwen4ExpConfig.from_dict(json.loads(original))
    with TurboModel.init_context(config, EngineConfig.from_dict({"mtp": {"enabled": enabled}})):
        pass

    _sync_mtp_layer_count(config_path, config.to_dict())

    if enabled:
        assert config_path.read_bytes() == original
    else:
        text["mtp"]["num_hidden_layers"] = 0
        if flat_alias:
            text["mtp_num_hidden_layers"] = 0
        assert json.loads(config_path.read_text()) == source
    assert Qwen4ExpConfig.from_pretrained(tmp_path).num_nextn_predict_layers == int(enabled)


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
@pytest.mark.parametrize("location", ["top", "text", "both", "text_only_model"])
def test_flash_next_exports_the_normalized_nextn_alias(tmp_path, location, enabled):
    config_class = Qwen4ExpTextConfig if location == "text_only_model" else Qwen4ExpConfig

    def on_disk_config(count):
        if location == "text_only_model":
            return {"model_type": "qwen4_exp_text", "num_nextn_predict_layers": count}
        text = {}
        data = {"model_type": "qwen4_exp", "text_config": text}
        if location in ("top", "both"):
            data["num_nextn_predict_layers"] = count
        if location in ("text", "both"):
            text["num_nextn_predict_layers"] = count
        if location == "both":
            text.update(mtp_num_hidden_layers=count, mtp={"num_hidden_layers": count, "rope_theta": 10000000})
        return data

    path = tmp_path / "config.json"
    path.write_text(json.dumps(on_disk_config(1), separators=(",", ":")))
    original = path.read_bytes()
    config = config_class.from_pretrained(tmp_path)
    assert config.num_nextn_predict_layers == 1
    with TurboModel.init_context(config, EngineConfig.from_dict({"mtp": {"enabled": enabled}})):
        pass

    _sync_mtp_layer_count(path, config.to_dict())

    if enabled:
        assert path.read_bytes() == original
    assert json.loads(path.read_text()) == on_disk_config(int(enabled))
    assert config_class.from_pretrained(tmp_path).num_nextn_predict_layers == int(enabled)


@pytest.mark.parametrize("empty_text", [None, {}, {"mtp": None}, {"mtp": {}}])
def test_empty_mtp_sections_are_left_as_serialized(tmp_path, empty_text):
    source = {"text_config": empty_text, "use_cache": True}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(source, separators=(",", ":")))
    original = config_path.read_bytes()

    _sync_mtp_layer_count(config_path, {"text_config": {"mtp": {"num_hidden_layers": 0}}})

    assert config_path.read_bytes() == original


def test_mtp_layer_count_is_read_where_the_source_declares_it(tmp_path):
    # Kimi-K2.5 has no top-level MTP property, so training keeps the nested value.
    config = KimiK25Config(text_config={"num_nextn_predict_layers": 1})
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict(), separators=(",", ":")))
    original = config_path.read_bytes()
    _disable_mtp(config)

    _sync_mtp_layer_count(config_path, config.to_dict())

    assert config_path.read_bytes() == original


def test_hf_export_copies_the_source_config(tmp_path):
    source = tmp_path / "source"
    PretrainedConfig(num_nextn_predict_layers=1, use_cache=True).save_pretrained(source)
    (source / "tokenizer_config.json").write_text("{}")
    config = PretrainedConfig.from_pretrained(source)
    # Activation checkpointing disables the KV cache during training.
    config.use_cache = False
    _disable_mtp(config)

    saver = ShardedParamManager.__new__(ShardedParamManager)
    saver.rank = 0
    saver.world_size = 1
    saver.sharded_param_groups = []
    saver.local_params = set()
    saver.src_path = source
    saver.processing_class = None
    saver.model = SimpleNamespace(config=config)
    saver._src_metadata = {}
    export = tmp_path / "export"
    export.mkdir()
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    try:
        saver.save_hf({}, export)
    finally:
        dist.destroy_process_group()

    expected = json.loads((source / "config.json").read_text())
    expected["num_nextn_predict_layers"] = 0
    assert json.loads((export / "config.json").read_text()) == expected
    assert (export / "tokenizer_config.json").read_text() == "{}"
    assert (export / "model.safetensors.index.json").is_file()
