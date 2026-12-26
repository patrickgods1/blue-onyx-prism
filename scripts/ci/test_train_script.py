"""Checks of scripts/train_model.py that need no torch, no GPU and no dataset.

Which GPU a run trains on: transformers' Trainer takes every card it sees and `cuda:0` of them, whatever
`--device` says, so for that trainer `main()` shows PyTorch only the chosen card
(`CUDA_VISIBLE_DEVICES`). `torch` and the trainers are stand-ins here: the test runs the real `main()`
and looks at what the variable was at PyTorch's first look at the GPUs, at the device each trainer got and
at the one the events name.

Stdlib only; run with `-I`. Usage: python -I scripts/ci/test_train_script.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VISIBLE = "CUDA_VISIBLE_DEVICES"
ORDER = "CUDA_DEVICE_ORDER"


def load():
    spec = importlib.util.spec_from_file_location("train_model", ROOT / "scripts" / "train_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def the_chosen_card_is_the_one_entry_left(m) -> None:
    for device, visible, want in [
        # Not set: N itself.
        ("cuda:1", None, "1"), ("cuda:0", None, "0"), ("cuda", None, "0"), ("auto", None, "0"), (" CUDA:2 ", None, "2"),
        # Set: N counts within the list, whose entries stay as they are.
        ("cuda:1", "2,3", "3"), ("cuda:0", "2,3", "2"), ("auto", "3, 1", "3"), ("cuda:1", "3, 1 ", "1"),
        ("cuda:1", "GPU-a,GPU-b", "GPU-b"), ("cuda:0", "MIG-1/2/3", "MIG-1/2/3"),
        # Every card hidden: none is shown again.
        ("auto", "", ""), ("cuda:0", "-1", "-1"),
        # No CUDA card asked for.
        ("cpu", "2,3", None), ("mps", None, None), ("cuda:x", None, None), ("1", "2,3", None),
    ]:
        got = m.own_card(device, visible)
        assert got == want, f"--device {device!r}, {VISIBLE}={visible!r}: {got!r}, expected {want!r}"
    for device, visible in [("cuda:2", "0,1"), ("cuda:1", "")]:
        try:
            got = m.own_card(device, visible)
        except SystemExit as e:
            assert device in str(e) and VISIBLE in str(e), e
        else:
            raise AssertionError(f"{device} of {VISIBLE}={visible!r} is not there, got {got!r}")


class Environ(dict):
    """The environment as Windows keeps it: an empty value written to it unsets the variable."""

    def __setitem__(self, key: str, value: str) -> None:
        if value:
            super().__setitem__(key, value)
        else:
            self.pop(key, None)


def train(m, trainer: str, device: str, visible: str | None, *more: str) -> dict:
    """The real `main()` of a run with `--device device`: what each part of it saw."""
    seen = {"events": {}, "log": []}

    def is_available() -> bool:
        seen.setdefault("first look", (os.environ.get(VISIBLE), os.environ.get(ORDER)))
        return os.environ.get(VISIBLE) != ""

    def fake(name: str):
        def run(a, device, names, em):
            seen["trainer"], seen["device"] = name, device
            return {"onnx": "m.onnx", "yaml": "m.yaml", "family": "detr", "names": names}
        return run

    m.train_ultralytics, m.train_rfdetr, m.train_transformers = map(fake, ("ultralytics", "rfdetr", "transformers"))
    m.watch_parent, m.record_family = (lambda: None), (lambda a, out: None)
    m.load_export_module, m.device_info = (lambda path: None), (lambda: {})
    m.event = lambda kind, **fields: seen["events"].update({kind: fields.get("device")})
    m.log = seen["log"].append
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=is_available)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: device == "mps"))
    argv, env = sys.argv, os.environ
    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "classes.txt").write_text("person\n", encoding="utf-8")
            for split in ("train", "valid"):
                (d / f"{split}.txt").write_text("images/a.jpg\n", encoding="utf-8")
            sys.modules["torch"] = torch
            start = {k: v for k, v in env.items() if k != VISIBLE} | {ORDER: "PCI_BUS_ID"}
            os.environ = Environ(start if visible is None else start | {VISIBLE: visible})
            sys.argv = ["train_model.py", "--trainer", trainer, "--family", "dfine", "--size", "s", "--name", "m",
                        "--weights", str(d), "--data", str(d), "--out-dir", str(d / "out"), "--work", str(d / "work"),
                        "--export-script", "x.py", "--device", device, *more]
            assert m.main() == 0
            seen["after"] = os.environ.get(VISIBLE)
    finally:
        sys.argv, os.environ = argv, env
        del sys.modules["torch"]
    return seen


def only_transformers_gets_the_chosen_card_alone(m) -> None:
    def expect(what: str, seen: dict, visible, device: str, shown: str) -> None:
        want = {"first look": (visible, "PCI_BUS_ID"), "device": device, "after": visible,
                "events": {"start": shown, "done": shown}}
        got = {k: seen.get(k) for k in want}
        assert got == want, f"{what}: {got}, expected {want}"
        # PyTorch's own messages then name another number than the one chosen: the log says so.
        renamed = [line for line in seen["log"] if shown in line and "GPU 0" in line]
        assert len(renamed) == (device != shown), f"{what}: {seen['log']}"

    # The variable is set before PyTorch looks (it reads it once), the card is then the only one, and the
    # events still name the one that was chosen.
    expect("transformers", train(m, "transformers", "cuda:1", None), "1", "cuda:0", "cuda:1")
    expect("transformers, a list", train(m, "transformers", "cuda:1", "2,3"), "3", "cuda:0", "cuda:1")
    expect("transformers, automatic", train(m, "transformers", "auto", None), "0", "cuda:0", "cuda:0")
    # These two train on `--device` themselves.
    for trainer in ("ultralytics", "rfdetr"):
        for visible in (None, "2,3"):
            seen = train(m, trainer, "cuda:1", visible)
            assert seen["trainer"] == trainer, seen
            expect(trainer, seen, visible, "cuda:1", "cuda:1")
    # Every card hidden stays so.
    seen = train(m, "transformers", "auto", "", "--allow-cpu")
    assert (seen["first look"][0], seen["device"], seen["after"]) == ("", "cpu", ""), seen
    # Neither the CPU nor MPS is a card.
    for device, more in (("cpu", ("--allow-cpu",)), ("mps", ())):
        seen = train(m, "transformers", device, None, *more)
        assert (seen["device"], seen["after"], seen["events"]) == (device, None, {"start": device, "done": device}), seen


def main() -> int:
    for check in (the_chosen_card_is_the_one_entry_left, only_transformers_gets_the_chosen_card_alone):
        check(load())
        print(f"{check.__name__.replace('_', ' ')}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
