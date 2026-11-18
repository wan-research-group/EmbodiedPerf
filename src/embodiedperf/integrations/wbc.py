"""Host-input / host-action adapters for whole-body control."""

from __future__ import annotations

import numpy as np


def onnx_session(path, *, device="cpu", device_id=0, threads=1):
    """Load a CPU or CUDA ONNX Runtime session in the caller's environment."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CUDA provider is unavailable")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [
            ("CUDAExecutionProvider", {"device_id": str(device_id), "use_tf32": "0"})
        ]
    elif device == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError("device must be cpu or cuda")
    session = ort.InferenceSession(str(path), options, providers=providers)
    expected = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    if session.get_providers()[0] != expected:
        raise RuntimeError(f"requested {expected}, got {session.get_providers()}")
    session.disable_fallback()
    return session


def _single_input(session, value):
    name = session.get_inputs()[0].name
    return session.run(None, {name: np.ascontiguousarray(value, dtype=np.float32)})[0]


def homie(balance, walk, observation, *, walking):
    return _single_input(walk if walking else balance, observation)


def sonic_decoder(decoder, observation):
    return _single_input(decoder, observation)


def full_sonic(encoder, decoder, encoder_observation, decoder_tail):
    token = _single_input(encoder, encoder_observation)
    return sonic_decoder(decoder, np.concatenate((token, decoder_tail), axis=1))


def metatron_onnx(session, observation, *, action_output="actions"):
    inputs = {
        item.name: np.ascontiguousarray(observation[item.name])
        for item in session.get_inputs()
    }
    return session.run([action_output], inputs)[0]


def metatron_torch(actor, observation, *, device, batch_size=(1,)):
    """Run an already-loaded native Metatron prior and materialize its action on the CPU."""
    import torch
    from tensordict import TensorDict

    with torch.inference_mode():
        inputs = {key: torch.as_tensor(observation[key]) for key in actor.in_keys}
        packed = TensorDict(inputs, batch_size=list(batch_size)).to(device)
        return actor.forward_deployable(packed)["action"].cpu().numpy()
