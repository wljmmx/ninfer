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
        "NINFER_CONSOLE_TUNED": "1",
    }
    assert Launcher.parse_console_env({"console_env": good}) == good
    for bad in [
        {"NINFER_EXPERT_PROFILE_POLICY": "off2"},
        {"NINFER_EXPERT_PROFILE_ADAPTIVE": "yes"},
        {"NINFER_EXPERT_PROFILE_BUCKET": "8k"},
        {"NINFER_WDDM_GOVERNOR": "true"},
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
# Task51: auto-shared KV/default does not force the low-memory geometry at the live
# free=22165 MiB, but the conservative credit must still downgrade genuine low-free starts.
if optin_profile.is_file():
    saved_kv = os.environ.pop("NINFER_KV_AUTO_LANE_TOKENS", None)
    try:
        mod.gpu_free_mib = lambda: 22165.0
        live = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True)
        assert live["NINFER_EXPERT_CACHE_MB"] == "16000"
        assert live["NINFER_QSA_STREAM_SLOTS"] == "49152"
        assert live["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "4"
        assert "NINFER_KV_AUTO_LANE_TOKENS" not in live
        assert "NINFER_CONSOLE_AUTO_SAFE" not in live
        mod.gpu_free_mib = lambda: 21000.0
        low = mod.q4native_console_tuned_env(qmodel, 262144, 4, enable=True)
        assert low["NINFER_EXPERT_CACHE_MB"] == "14000"
        assert low["NINFER_QSA_STREAM_SLOTS"] == "32768"
        assert low["NINFER_STATE_IMAGE_DEVICE_SLOTS"] == "1"
        assert low.get("NINFER_CONSOLE_AUTO_SAFE") == "1"
    finally:
        mod.gpu_free_mib = lambda: 23036.0
        if saved_kv is not None:
            os.environ["NINFER_KV_AUTO_LANE_TOKENS"] = saved_kv
# Task51: eager auto-graph only for q4native 1M/c8; 262k C4 keeps CUDA graph.
assert mod.console_auto_no_cuda_graph(qmodel, 262144) is False
assert mod.console_auto_no_cuda_graph(qmodel, 1048576) is True
# Task51: DFlash2 draft cap for tuned long-context scene (k6), explicit <=6 preserved.
tuned_flag = {"NINFER_TUNED_CONSOLE_PRESET": "q4native-262k-c4"}
out, notes = mod.cap_console_draft_tokens(
    ["--spec", "dflash2", "--draft-tokens", "12", "--vision"], tuned_flag)
assert out[-3:] == ["--draft-tokens", "6", "--vision"] and notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2"], tuned_flag)
assert out == ["--spec", "dflash2", "--draft-tokens", "6"] and notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2", "--draft-tokens", "4"], tuned_flag)
assert out == ["--spec", "dflash2", "--draft-tokens", "4"] and not notes
out, notes = mod.cap_console_draft_tokens(["--spec", "dflash2", "--draft-tokens", "12"], {})
assert out == ["--spec", "dflash2", "--draft-tokens", "12"] and not notes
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
