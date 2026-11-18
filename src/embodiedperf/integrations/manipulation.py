"""Policy calls for already-loaded manipulation models and benchmark observations."""

from __future__ import annotations

import base64

import numpy as np


def _libero_images(obs, size):
    from openpi_client import image_tools

    return [
        image_tools.convert_to_uint8(
            image_tools.resize_with_pad(obs[key][::-1, ::-1], size, size)
        )
        for key in ("agentview_image", "robot0_eye_in_hand_image")
    ]


def _libero_state(obs):
    quat = np.asarray(obs["robot0_eef_quat"])
    w = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - w * w)
    axis_angle = (
        2.0 * np.arccos(w) * quat[:3] / denominator if denominator else np.zeros(3)
    )
    return np.concatenate(
        (obs["robot0_eef_pos"], axis_angle, obs["robot0_gripper_qpos"])
    )


def _robotwin_images(obs, cameras):
    return [obs["observation"][name]["rgb"] for name in cameras]


def openpi_libero(policy, obs, prompt, **infer_options):
    """π₀.₅/openpi LIBERO call, including resizing and host-visible actions."""
    front, wrist = _libero_images(obs, 224)
    payload = {
        "observation/image": front,
        "observation/wrist_image": wrist,
        "observation/state": _libero_state(obs),
        "prompt": prompt,
    }
    return np.asarray(policy.infer(payload, **infer_options)["actions"])


def pi05_robotwin_observe(policy, obs):
    """Update the native observation history on request and intermediate action steps."""
    images = _robotwin_images(obs, ("head_camera", "right_camera", "left_camera"))
    policy.update_observation_window(images, obs["joint_action"]["vector"])


def pi05_robotwin(policy, obs):
    pi05_robotwin_observe(policy, obs)
    return np.asarray(policy.get_action())


class DM05Client:
    """Use the native DM0.5 HTTP transport, including image encoding and response decoding."""

    def __init__(self, endpoint, *, timeout=180):
        self.endpoint = endpoint
        self.timeout = timeout

    def libero(self, obs, prompt):
        return self._request(_libero_images(obs, 256), _libero_state(obs), prompt)

    def robotwin(self, obs, prompt):
        images = _robotwin_images(obs, ("head_camera", "left_camera", "right_camera"))
        return self._request(images, obs["joint_action"]["vector"], prompt)

    def _request(self, images, state, prompt):
        import cv2
        import requests

        encoded = {}
        for index, image in enumerate(images, start=1):
            bgr = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            ok, data = cv2.imencode(".png", bgr)
            if not ok:
                raise ValueError("could not encode policy observation as PNG")
            encoded[str(index)] = base64.b64encode(data.tobytes()).decode("ascii")
        observation = {
            "prompt": prompt,
            "state": np.asarray(state, dtype=np.float32).tolist(),
            "images": encoded,
        }
        response = requests.post(
            self.endpoint,
            json={"observation": observation, "sampling": {}},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return np.asarray(response.json()["actions"], dtype=np.float32)


def fastwam_libero(predict_action_chunk, obs, prompt, **deployment):
    """Bind the upstream evaluator's model, processor, cfg, horizon, size and device."""
    actions, _, _ = predict_action_chunk(obs=obs, task_description=prompt, **deployment)
    return np.asarray(actions)


def fastwam_robotwin(policy, obs, prompt):
    return np.asarray(policy._infer_action_chunk(obs, prompt))


def turbovla_libero(policy, obs, prompt, *, execute_steps=12):
    from turbovla.evaluation.policy import rotate_libero_image, state_from_libero_obs

    return np.asarray(
        policy.predict_env_action_chunk(
            rotate_libero_image(obs["agentview_image"]),
            rotate_libero_image(obs["robot0_eye_in_hand_image"]),
            prompt,
            state_from_libero_obs(obs),
            execute_steps=execute_steps,
        )
    )


def turbovla_robotwin(policy, obs, prompt, *, action_index):
    images = _robotwin_images(obs, ("head_camera", "left_camera", "right_camera"))
    payload = {
        "state": np.asarray(obs["joint_action"]["vector"]).copy(),
        "lang": prompt,
        "image": [image.copy() for image in images],
    }
    return np.asarray(policy.step(payload, step=action_index))
