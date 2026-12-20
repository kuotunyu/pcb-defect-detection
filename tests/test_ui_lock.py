"""Keep the review workstation independent of the historical training environment."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ui_lock_matches_space_pins_and_excludes_training_packages() -> None:
    direct = (ROOT / "app/requirements.txt").read_text(encoding="utf-8").splitlines()
    lock = (ROOT / "tools/ui/requirements.lock.txt").read_text(encoding="utf-8")
    pins = set()
    for entry in lock.replace("\\\n", " ").splitlines():
        if not entry.strip() or entry.startswith("#"):
            continue
        requirement, sep, hashes = entry.partition("--hash=sha256:")
        assert sep and hashes.strip(), entry[:80]
        name, eq, version = requirement.partition("==")
        assert eq and version.strip(), requirement
        normalized = name.strip().lower().replace("_", "-")
        assert not normalized.startswith(
            ("torch", "ultralytics", "tensorrt", "nvidia-", "cuda-", "onnxruntime-gpu")
        ), name
        pins.add((normalized, version.strip().replace(" ;", ";").replace('"', "'")))

    for line in direct:
        if not line.strip() or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        assert (name.replace("_", "-"), version.replace('"', "'")) in pins

    sdk = next(
        line.split(":", 1)[1].strip()
        for line in (ROOT / "app/README.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("sdk_version:")
    )
    assert f"gradio=={sdk}" in direct
