import json
from types import SimpleNamespace
import pytest
from fourier.vp2_evaluation import checkpoint_input_contract


def legacy(tmp_path, modules=None):
    modules = {"action": {"in_chans": 20}} if modules is None else modules
    cfg = {"_target_": "stable_worldmodel.wm.PreJEPA", "history_size": 3,
           "predictor": {"num_frames": 3}, "extra_encoders": {"modules": modules}}
    (tmp_path/"config.json").write_text(json.dumps(cfg))
    model = SimpleNamespace(extra_encoders=dict.fromkeys(modules),
                            predictor=SimpleNamespace(num_frames=3))
    return model, {"model_family": "dinowm", "action_block": 5}, tmp_path/"weights.pt"


def test_missing_legacy_image_keys_are_derived_from_loaded_model(tmp_path):
    model, info, cp = legacy(tmp_path)
    result = checkpoint_input_contract(model, info, cp, ["pixels"])
    assert result["observation_keys"] == ["pixels"]
    assert result["observation_keys_source"] == "strictly_loaded_PreJEPA_config"
    assert "observation_keys" not in info  # Never rewrite checkpoint metadata.


def test_proprio_checkpoint_cannot_be_inferred_as_image_only(tmp_path):
    model, info, cp = legacy(tmp_path, {"action": {"in_chans": 20}, "proprio": {"in_chans": 7}})
    with pytest.raises(ValueError):checkpoint_input_contract(model, info, cp, ["pixels"])


@pytest.mark.parametrize("change", ["action", "history", "target", "model_keys", "block"])
def test_inconsistent_or_unknown_contract_stays_rejected(tmp_path, change):
    model, info, cp = legacy(tmp_path)
    path=tmp_path/"config.json";cfg=json.loads(path.read_text())
    if change == "action":cfg["extra_encoders"]["modules"]["action"]["in_chans"]=10
    elif change == "history":model.predictor.num_frames=2
    elif change == "target":cfg["_target_"]="unknown.Model"
    elif change == "model_keys":model.extra_encoders["proprio"]=None
    else:info["action_block"]=1
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):checkpoint_input_contract(model, info, cp, ["pixels"])


def test_explicit_wrong_declaration_is_not_repaired(tmp_path):
    model, info, cp = legacy(tmp_path);info["observation_keys"]=["pixels","proprio"]
    with pytest.raises(ValueError):checkpoint_input_contract(model, info, cp, ["pixels"])
