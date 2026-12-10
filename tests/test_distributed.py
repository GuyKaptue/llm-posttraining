from llmpt.distributed import fsdp_kwargs, torchrun_command


def test_fsdp_kwargs_full_shard():
    kw = fsdp_kwargs("FULL_SHARD", transformer_layer_cls=["Qwen2DecoderLayer"])
    assert kw["fsdp"] == "full_shard auto_wrap"
    assert kw["fsdp_config"]["activation_checkpointing"] is True
    assert kw["fsdp_config"]["transformer_layer_cls_to_wrap"] == ["Qwen2DecoderLayer"]


def test_torchrun_command_shape():
    cmd = torchrun_command("configs/x.yaml", 4)
    assert cmd.startswith("torchrun --nproc_per_node=4 ")
    assert "llmpt.sft --config configs/x.yaml" in cmd
