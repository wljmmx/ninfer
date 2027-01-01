"""CPU-only tests for the console's startup hot-set/WDDM env pass-through."""
import importlib.util
import os
from pathlib import Path
import tempfile

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lmcache_console_for_test", here / "lmcache_console.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
Launcher = mod.Launcher

assert Launcher.parse_console_env({}) == {}
assert Launcher.parse_console_env({"console_env": None}) == {}
assert Launcher.STARTUP_ENV_SPECS["NINFER_CONTROLLER_RECIPE"] == ("enum", ("0", "1"))
assert Launcher.STARTUP_ENV_SPECS["NINFER_PREFILL_HOST_STAGE"] == (
    "enum", ("0", "1", "auto", "off"))
assert Launcher.STARTUP_ENV_SPECS["NINFER_HEAT_POLICY"] == ("enum", ("0", "1", "auto"))
assert Launcher.STARTUP_ENV_SPECS["NINFER_PROMPT_WARM"] == ("enum", ("0", "1"))
# Regression: the instance's `console_env` dict must not shadow the validator called by start().
_instance = object.__new__(Launcher)
_instance.console_env = {}
assert _instance.parse_console_env({}) == {}
with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fh:
    profile = fh.name
try:
    good = {
        "NINFER_EXPERT_PROFILE_ADAPTIVE": "1",
        "NINFER_EXPERT_PROFILE_POLICY": "auto",
        "NINFER_EXPERT_PROFILE_BUCKET": "262k",
        "NINFER_EXPERT_PROFILE": profile,
        "NINFER_WDDM_GOVERNOR": "0",
        "NINFER_PREFILL_HOST_STAGE": "1",
        "NINFER_HEAT_POLICY": "auto",
        "NINFER_PROMPT_WARM": "0",
        "NINFER_CONSOLE_TUNED": "1",
        "NINFER_CONTROLLER_RECIPE": "0",
    }
    assert Launcher.parse_console_env({"console_env": good}) == good
    for bad in [
        {"NINFER_EXPERT_PROFILE_POLICY": "off2"},
        {"NINFER_EXPERT_PROFILE_ADAPTIVE": "yes"},
        {"NINFER_EXPERT_PROFILE_BUCKET": "8k"},
        {"NINFER_WDDM_GOVERNOR": "true"},
        {"NINFER_CONTROLLER_RECIPE": "true"},
        {"NINFER_PREFILL_HOST_STAGE": "2"},
        {"NINFER_HEAT_POLICY": "yes"},
        {"NINFER_PROMPT_WARM": "on"},
        {"NINFER_EXPERT_PROFILE": profile + ".missing"},
        {"NINFER_SOMETHING_NEW": "1"},
        {"NINFER_EXPERT_PROFILE": "x" * 5000},
    ]:
        try:
            Launcher.parse_console_env({"console_env": bad})
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid console_env: " + repr(bad))
finally:
    Path(profile).unlink(missing_ok=True)

# An explicit page choice wins over the tuned preset; an operator env still wins over both.
tuned = {"NINFER_EXPERT_PROFILE": "old.bin", "NINFER_QSA_STREAM_SLOTS": "49152",
         "NINFER_EXPERT_CACHE_MB": "16000", "NINFER_CPU_SPLIT_FAST": "1"}
env = {"NINFER_CPU_SPLIT_FAST": "0"}
page = {"NINFER_EXPERT_PROFILE": "new.bin", "NINFER_EXPERT_PROFILE_ADAPTIVE": "1"}
applied = mod.apply_console_startup_env(env, tuned, page)
assert "NINFER_CPU_SPLIT_FAST" not in applied and env["NINFER_CPU_SPLIT_FAST"] == "0"
assert env["NINFER_EXPERT_PROFILE"] == "new.bin"
assert env["NINFER_EXPERT_PROFILE_ADAPTIVE"] == "1"
assert env["NINFER_QSA_STREAM_SLOTS"] == "49152" and env["NINFER_EXPERT_CACHE_MB"] == "16000"
assert "NINFER_EXPERT_PROFILE" not in applied

# Unified recipe is the engine default (gate unset = default), so the console does not inject
# NINFER_CONTROLLER_RECIPE. The legacy NINFER_CONSOLE_TUNED=1 path must force gate 0 unless a
# caller explicitly provided a gate; explicit operator/page choices always win.
env = {}
assert mod.apply_console_recipe_compat(env, {}) is False
assert "NINFER_CONTROLLER_RECIPE" not in env
env = {"NINFER_CONSOLE_TUNED": "1"}
assert mod.apply_console_recipe_compat(env, {}) is True
assert env["NINFER_CONTROLLER_RECIPE"] == "0"
env = {"NINFER_CONSOLE_TUNED": "1", "NINFER_CONTROLLER_RECIPE": "1"}
assert mod.apply_console_recipe_compat(env, {}) is False
assert env["NINFER_CONTROLLER_RECIPE"] == "1"
env = {"NINFER_CONSOLE_TUNED": "0"}
assert mod.apply_console_recipe_compat(env, {}) is False
assert "NINFER_CONTROLLER_RECIPE" not in env

# Task14/04: the tuned preset never pins the QSA host-tier window to the old 524288 literal;
# qsa_host_tier_policy(mode) owns the bounded window cap (auto/stable 131072, large geometry
# 32768; performance 131072). The env stays an operator-only experiment override.
assert all(key != "NINFER_QSA_HOST_TIER_WINDOW" for key, _ in mod._Q4NATIVE_C4_TUNED_ENV)

# The legacy q4native preset is opt-in only: default off, enabled only by an explicit flag.
qmodel = r"R:\model\qwen4_35b_a3b_q4native\qwen4_35b_a3b_q4native.ninfer"
os.environ.pop("NINFER_CONSOLE_TUNED", None)
assert mod.q4native_console_tuned_env(qmodel, 262144, 4) == {}
assert mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=False) == {}
optin_profile = here.parents[1] / ".temp" / "qsa_stream" / "q4_expert_profile.bin"
if optin_profile.is_file():
    mod.gpu_free_mib = lambda: 23036.0
    optin = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True)
    assert optin and optin["NINFER_EXPERT_PROFILE"].endswith("q4_expert_profile.bin")
    assert optin["NINFER_TUNED_CONSOLE_PRESET"] == "q4native-262k-c4"
    assert "NINFER_QSA_HOST_TIER_WINDOW" not in optin
    # Task119: the abliterated q4native re-encode is the same Qwen4-35B q4native geometry
    # and must receive the same opt-in tuned preset (old gate dropped it because the filename
    # has `abliterated_` before `q4native`).
    qmodel_abl = (r"R:\model\qwen4_35b_a3b_abliterated_q4native"
                  r"\qwen4_35b_a3b_abliterated_q4native.ninfer")
    abl_optin = mod.q4native_console_tuned_env(qmodel_abl, 262144, 4, enable=True)
    assert abl_optin and abl_optin["NINFER_TUNED_CONSOLE_PRESET"] == "q4native-262k-c4"
    assert abl_optin["NINFER_EXPERT_PROFILE"] == optin["NINFER_EXPERT_PROFILE"]
    assert abl_optin["NINFER_EXPERT_CACHE_MB"] == optin["NINFER_EXPERT_CACHE_MB"]
    # Task95: the tuned near scene opts into the validated lease direct-DMA upload path. An
    # operator's explicit 0 still wins over the preset (apply_console_startup_env below).
    assert optin["NINFER_UPLOAD_ARENA_LEASE"] == "1"
    _saved_lease = os.environ.pop("NINFER_UPLOAD_ARENA_LEASE", None)
    try:
        _env = {"NINFER_UPLOAD_ARENA_LEASE": "0"}
        _applied = mod.apply_console_startup_env(
            _env, {"NINFER_UPLOAD_ARENA_LEASE": optin["NINFER_UPLOAD_ARENA_LEASE"]}, {})
        assert _env["NINFER_UPLOAD_ARENA_LEASE"] == "0"
        assert "NINFER_UPLOAD_ARENA_LEASE" not in _applied
    finally:
        if _saved_lease is not None:
            os.environ["NINFER_UPLOAD_ARENA_LEASE"] = _saved_lease
    # Task98: the same tuned q4native near preset selects raw resident GGML Q8_0 MTP experts.
    # Untuned selection stays empty above; an operator's explicit 0 still wins over this preset.
    assert optin["NINFER_MTP_RESIDENT_EXPERTS"] == "2"
    _saved_mtp_resident = os.environ.pop("NINFER_MTP_RESIDENT_EXPERTS", None)
    try:
        _env = {"NINFER_MTP_RESIDENT_EXPERTS": "0"}
        _applied = mod.apply_console_startup_env(
            _env, {"NINFER_MTP_RESIDENT_EXPERTS": optin["NINFER_MTP_RESIDENT_EXPERTS"]}, {})
        assert _env["NINFER_MTP_RESIDENT_EXPERTS"] == "0"
        assert "NINFER_MTP_RESIDENT_EXPERTS" not in _applied
    finally:
        if _saved_mtp_resident is not None:
            os.environ["NINFER_MTP_RESIDENT_EXPERTS"] = _saved_mtp_resident
    # Task102: the validated MTP graph set is scoped to tuned q4native + --spec mtp; the
    # DFlash2/default and no-spec tuned recipes must not inherit the doorbell/pool envs.
    mtp_graph_keys = (
        "NINFER_SPEC_GRAPH", "NINFER_CPU_DOORBELL", "NINFER_CPU_DOORBELL_GRAPH",
        "NINFER_POOL_ADMIT", "NINFER_POOL_SEAT", "NINFER_POOL_UPLOAD",
        "NINFER_AHEAD_BARRIER", "NINFER_SKIP_DRAFT_AHEAD", "NINFER_PUBLISH_FILL_WINDOW",
    )
    assert all(key not in optin for key in mtp_graph_keys)
    mtp_env = mod.q4native_console_tuned_env(
        qmodel, 262144, 4, enable=True, extra_args=["--spec", "mtp", "--draft-tokens", "3"])
    assert all(mtp_env.get(key) == "1" for key in mtp_graph_keys)
    dflash_env = mod.q4native_console_tuned_env(
        qmodel, 262144, 4, enable=True, extra_args=["--spec", "dflash2", "--draft-tokens", "12"])
    assert all(key not in dflash_env for key in mtp_graph_keys)
    # Task112: the exact DFlash2 pack-block graph is the normal decode default (controller /
    # engine-owned), recorded explicitly by the tuned DFlash2 recipe; explicit operator 0 wins.
    assert dflash_env.get("NINFER_DFLASH2_PACK_GRAPH") == "1"
    assert "NINFER_DFLASH2_PACK_GRAPH" not in mtp_env
    _saved_pack = os.environ.pop("NINFER_DFLASH2_PACK_GRAPH", None)
    try:
        _env = {"NINFER_DFLASH2_PACK_GRAPH": "0"}
        _applied = mod.apply_console_startup_env(
            _env, {"NINFER_DFLASH2_PACK_GRAPH": dflash_env["NINFER_DFLASH2_PACK_GRAPH"]}, {})
        assert _env["NINFER_DFLASH2_PACK_GRAPH"] == "0"
        assert "NINFER_DFLASH2_PACK_GRAPH" not in _applied
    finally:
        if _saved_pack is not None:
            os.environ["NINFER_DFLASH2_PACK_GRAPH"] = _saved_pack
    nosec_env = mod.q4native_console_tuned_env(
        qmodel, 262144, 4, enable=True, extra_args=["--spec", "none"])
    assert all(key not in nosec_env for key in mtp_graph_keys)
    _saved_graph = {key: os.environ.pop(key, None) for key in mtp_graph_keys}
    try:
        for key in mtp_graph_keys:
            _env = {key: "0"}
            _applied = mod.apply_console_startup_env(_env, {key: mtp_env[key]}, {})
            assert _env[key] == "0" and key not in _applied
    finally:
        for key, value in _saved_graph.items():
            if value is not None:
                os.environ[key] = value
    os.environ["NINFER_CONSOLE_TUNED"] = "1"
    assert mod.q4native_console_tuned_env(qmodel, 262144, 4)
    os.environ["NINFER_CONSOLE_TUNED"] = "0"
    assert mod.q4native_console_tuned_env(qmodel, 262144, 4) == {}
    os.environ.pop("NINFER_CONSOLE_TUNED", None)
# Packaged releases place the profile beside the console (profiles/), not at the source-tree
# .temp/qsa_stream path. Regression: the older lookup returned {} and silently skipped the preset.
_saved_file = mod.__file__
try:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "console"
        pkg.mkdir()
        (pkg / "lmcache_console.py").touch()
        profile_dir = Path(td) / "profiles"
        profile_dir.mkdir()
        (profile_dir / "q4_expert_profile.bin").write_bytes(b"x")
        mod.__file__ = str(pkg / "lmcache_console.py")
        mod.gpu_free_mib = lambda: 23036.0
        packaged = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True)
        assert packaged, "packaged console must find profiles/q4_expert_profile.bin"
        assert packaged["NINFER_EXPERT_PROFILE"] == str(profile_dir / "q4_expert_profile.bin")
finally:
    mod.__file__ = _saved_file
# Task51: live validation showed full geometry+vision+DFlash2 needs very high headroom;
# near EC14900/slots49152/state1 is the measured safe tier at free=22165, low below 22000.
if optin_profile.is_file():
    saved_kv = os.environ.pop("NINFER_KV_AUTO_LANE_TOKENS", None)
    heavy = ["--vision", "--spec", "dflash2", "--draft-tokens", "12"]
    try:
        mod.gpu_free_mib = lambda: 22165.0
        live = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True, extra_args=heavy)
        assert live["NINFER_EXPERT_CACHE_MB"] == "14500"
        assert live["NINFER_QSA_STREAM_SLOTS"] == "49152"
        assert live["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "1"
        assert live["NINFER_KV_AUTO_LANE_TOKENS"] == "262144"
        assert live["NINFER_CONSOLE_AUTO_SAFE"] == "1"
        mod.gpu_free_mib = lambda: 23000.0
        heavy23000 = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True, extra_args=heavy)
        assert heavy23000["NINFER_EXPERT_CACHE_MB"] == "14500"
        healthy = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True)
        assert healthy["NINFER_EXPERT_CACHE_MB"] == "16000"
        assert healthy["NINFER_QSA_STREAM_SLOTS"] == "49152"
        assert healthy["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "4"
        assert "NINFER_CONSOLE_AUTO_SAFE" not in healthy
        mod.gpu_free_mib = lambda: 24500.0
        full_heavy = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True, extra_args=heavy)
        assert full_heavy["NINFER_EXPERT_CACHE_MB"] == "16000"
        assert full_heavy["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "4"
        mod.gpu_free_mib = lambda: 21000.0
        low = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True, extra_args=heavy)
        assert low["NINFER_EXPERT_CACHE_MB"] == "14000"
        assert low["NINFER_QSA_STREAM_SLOTS"] == "32768"
        assert low["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "1"
        assert low.get("NINFER_CONSOLE_AUTO_SAFE") == "1"
        mod.gpu_free_mib = lambda: 21900.0
        low2 = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True, extra_args=heavy)
        assert low2["NINFER_EXPERT_CACHE_MB"] == "14000"
    finally:
        mod.gpu_free_mib = lambda: 23036.0
        if saved_kv is not None:
            os.environ["NINFER_KV_AUTO_LANE_TOKENS"] = saved_kv
# Task51 correction: console never auto-adds --no-cuda-graph; only explicit pass-through.
_source = (here / "lmcache_console.py").read_text(encoding="utf-8")
assert "console_auto_no_cuda_graph" not in _source
assert 'extra.append("--no-cuda-graph")' not in _source
# Task51: DFlash2 draft default for tuned long-context scene (task50 k12 fastest at262k); explicit
# operator values (including 13..15) are never capped.
tuned_flag = {"NINFER_TUNED_CONSOLE_PRESET": "q4native-262k-c4"}
out, notes = mod.cap_console_draft_tokens(
    ["--spec", "dflash2", "--draft-tokens", "12", "--vision"], tuned_flag)
assert out[-3:] == ["--draft-tokens", "12", "--vision"] and not notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2"], tuned_flag)
assert out == ["--spec", "dflash2", "--draft-tokens", "7"] and notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2", "--draft-tokens", "15"], tuned_flag)
assert out == ["--spec", "dflash2", "--draft-tokens", "15"] and not notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2", "--draft-tokens", "4"], tuned_flag)
assert out == ["--spec", "dflash2", "--draft-tokens", "4"] and not notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2", "--draft-tokens", "12"], {})
assert out == ["--spec", "dflash2", "--draft-tokens", "12"] and not notes
# Unified q4native 262k/DFlash2 without a legacy tuned dict must still get the measured k12
# default (the only thing that used to trigger it was ``tuned`` being non-empty). Explicit
# operator draft values and all non-DFlash2 launches stay untouched.
_saved_env = {key: os.environ.pop(key, None) for key in
              ("NINFER_CONTROLLER_RECIPE", "NINFER_CONSOLE_TUNED", "NINFER_FAMILY_DEFAULTS",
               "NINFER_EXPERT_PROFILE", "NINFER_EXPERT_PROFILE_POLICY",
               "NINFER_EXPERT_PROFILE_ADAPTIVE", "NINFER_PREFILL_HOST_STAGE",
               "NINFER_HEAT_POLICY", "NINFER_PROMPT_WARM")}
try:
    assert mod.console_recipe_gate({}) == "default"
    assert mod.console_recipe_gate({"NINFER_CONTROLLER_RECIPE": "0"}) == "off"
    assert mod.console_recipe_gate({"NINFER_CONTROLLER_RECIPE": "1"}) == "on"
    assert mod.unified_recipe_draft_default(qmodel, 262144, 4, {}) is True
    for conc in range(1, 9):
        assert mod.unified_recipe_draft_default(qmodel, 262144, conc, {})
    assert not mod.unified_recipe_draft_default(qmodel, 131072, 4, {})
    assert mod.unified_recipe_draft_default(qmodel, 262144, 3, {})
    assert not mod.unified_recipe_draft_default(qmodel, 262144, 16, {})
    assert not mod.unified_recipe_draft_default(
        r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer", 262144, 4, {})
    assert not mod.unified_recipe_draft_default(
        qmodel, 262144, 4, {"NINFER_CONTROLLER_RECIPE": "0"})
    assert mod.unified_recipe_draft_default(
        qmodel, 262144, 4, {"NINFER_CONTROLLER_RECIPE": "1"})
    assert not mod.unified_recipe_draft_default(
        qmodel, 262144, 4, {"NINFER_CONSOLE_TUNED": "1"})
    os.environ["NINFER_FAMILY_DEFAULTS"] = "0"
    assert not mod.unified_recipe_draft_default(qmodel, 262144, 4, {})
    os.environ.pop("NINFER_FAMILY_DEFAULTS", None)
    os.environ["NINFER_CONSOLE_TUNED"] = "1"
    assert mod.console_recipe_gate({}) == "off"
    assert not mod.unified_recipe_draft_default(qmodel, 262144, 4, {})
    os.environ.pop("NINFER_CONSOLE_TUNED", None)
    out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2"], {}, unified=True)
    assert out == ["--spec", "dflash2", "--draft-tokens", "7"] and notes
    assert "unified controller recipe" in notes[0]
    out, notes = mod.cap_console_draft_tokens(
        ["--spec", "dflash2", "--draft-tokens", "7"], {}, unified=True)
    assert out == ["--spec", "dflash2", "--draft-tokens", "7"] and not notes
    out, notes = mod.cap_console_draft_tokens(["--spec", "mtp"], {}, unified=True)
    assert out == ["--spec", "mtp"] and not notes
    out, notes = mod.cap_console_draft_tokens(
        ["--spec", "dflash2"], {"NINFER_CONSOLE_TUNED": "1"})
    assert out == ["--spec", "dflash2", "--draft-tokens", "7"] and notes
    out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2"], {})
    assert out == ["--spec", "dflash2"] and not notes
    # Unified default q4native 262k also gets the measured fixed expert profile (default live
    # target: fixed profile + stable EC). Explicit profile/policy/adaptive settings opt out.
    if optin_profile.is_file():
        assert mod.console_expert_profile_path() == optin_profile
        for conc in range(1, 9):
            assert mod.default_console_expert_profile(qmodel, 262144, conc, {}) == {
                "NINFER_EXPERT_PROFILE": str(optin_profile)}
        for explicit in (
            {"NINFER_EXPERT_PROFILE": str(optin_profile)},
            {"NINFER_EXPERT_PROFILE_POLICY": "auto"},
            {"NINFER_EXPERT_PROFILE_POLICY": "off"},
            {"NINFER_EXPERT_PROFILE_ADAPTIVE": "1"},
            {"NINFER_EXPERT_PROFILE_ADAPTIVE": "0"},
        ):
            assert mod.default_console_expert_profile(qmodel, 262144, 4, explicit) == {}
        assert mod.default_console_expert_profile(
            qmodel, 131072, 4, {}) == {}
        assert mod.default_console_expert_profile(
            qmodel, 262144, 3, {}) == {"NINFER_EXPERT_PROFILE": str(optin_profile)}
        assert mod.default_console_expert_profile(
            r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer", 262144, 4, {}) == {}
        assert mod.default_console_expert_profile(
            qmodel, 262144, 4, {"NINFER_CONTROLLER_RECIPE": "0"}) == {}
        assert mod.default_console_expert_profile(
            qmodel, 262144, 4, {}, tuned={"NINFER_TUNED_CONSOLE_PRESET": "q4native-262k-c4"}) == {}
        # Explicit operator env also opts out (policy=auto / adaptive=1 keep dynamic learning).
        os.environ["NINFER_EXPERT_PROFILE_POLICY"] = "auto"
        assert mod.default_console_expert_profile(qmodel, 262144, 4, {}) == {}
        os.environ.pop("NINFER_EXPERT_PROFILE_POLICY", None)
        os.environ["NINFER_EXPERT_PROFILE_ADAPTIVE"] = "1"
        assert mod.default_console_expert_profile(qmodel, 262144, 4, {}) == {}
        os.environ.pop("NINFER_EXPERT_PROFILE_ADAPTIVE", None)
        # Missing profile file -> no implicit profile.
        _saved_lookup = mod.console_expert_profile_path
        mod.console_expert_profile_path = lambda: None
        try:
            assert mod.default_console_expert_profile(qmodel, 262144, 4, {}) == {}
        finally:
            mod.console_expert_profile_path = _saved_lookup
        # Unified default q4native 262k enables bounded prefill host staging; explicit page or
        # operator values opt out, non-unified/tuned launches are untouched.
        assert mod.default_console_prefill_stage_env(qmodel, 262144, 4, {}) == {
            "NINFER_PREFILL_HOST_STAGE": "1"}
        for conc in range(1, 9):
            assert mod.default_console_prefill_stage_env(qmodel, 262144, conc, {}) == {
                "NINFER_PREFILL_HOST_STAGE": "1"}
        for explicit in ({"NINFER_PREFILL_HOST_STAGE": "0"},
                         {"NINFER_PREFILL_HOST_STAGE": "off"},
                         {"NINFER_PREFILL_HOST_STAGE": "auto"}):
            assert mod.default_console_prefill_stage_env(
                qmodel, 262144, 4, explicit) == {}
        assert mod.default_console_prefill_stage_env(qmodel, 131072, 4, {}) == {}
        assert mod.default_console_prefill_stage_env(qmodel, 262144, 3, {}) == {
            "NINFER_PREFILL_HOST_STAGE": "1"}
        assert mod.default_console_prefill_stage_env(
            r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer", 262144, 4, {}) == {}
        assert mod.default_console_prefill_stage_env(
            qmodel, 262144, 4, {"NINFER_CONTROLLER_RECIPE": "0"}) == {}
        assert mod.default_console_prefill_stage_env(
            qmodel, 262144, 4, {},
            tuned={"NINFER_TUNED_CONSOLE_PRESET": "q4native-262k-c4"}) == {}
        os.environ["NINFER_PREFILL_HOST_STAGE"] = "0"
        assert mod.default_console_prefill_stage_env(qmodel, 262144, 4, {}) == {}
        os.environ.pop("NINFER_PREFILL_HOST_STAGE", None)
        assert "default_stage_env = default_console_prefill_stage_env(" in _source
    assert "unified_dflash_default" in _source and "unified=unified_dflash_default" in _source
    assert "default_profile_env = default_console_expert_profile(" in _source
finally:
    for _key, _value in _saved_env.items():
        if _value is not None:
            os.environ[_key] = _value
# Long context must not silently rewrite the chosen precision artifact back to q4native.
precision_model = Path(r"R:\model\qwen4_35b_a3b\qwen4_35b_a3b.ninfer")
got, notes = mod.console_long_context_model(precision_model, 262144)
assert got == precision_model and notes == []
got, notes = mod.console_long_context_model(Path(qmodel), 262144)
assert got == Path(qmodel) and notes and "q4native kept" in notes[0]
# The same-origin POST proxy must route runtime hot-set writes to the engine.
source = (here / "lmcache_console.py").read_text(encoding="utf-8")
assert '"/api/control/hot_set": "/control/hot_set"' in source
print("console startup env: ok")
