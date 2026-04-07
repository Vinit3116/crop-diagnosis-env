"""
client.py — Synchronous REST client for the Crop Diagnosis RL Environment.

Used by inference.py to communicate with the running FastAPI server.
All calls use requests with a 30s timeout — safe against server stalls.
"""

import requests
from typing import Optional


class CropEnvClient:
    """
    Thin REST wrapper around the environment server.
    Matches the OpenEnv interface: reset(), step(), state(), close()
    """

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def reset(
        self,
        task_id: str = "easy_diagnosis",
        seed: Optional[int] = None,
    ) -> dict:
        """Start a new episode. Returns the initial observation dict."""
        resp = requests.post(
            f"{self.base_url}/reset",
            json={"seed": seed, "task_id": task_id},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["observation"]

    def step(self, action: dict) -> dict:
        """Execute one action. Returns {observation, reward, done, info}."""
        resp = requests.post(
            f"{self.base_url}/step",
            json={"action": action},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    def state(self) -> dict:
        """Return full episode state (hidden truth). Used by grader."""
        resp = requests.get(f"{self.base_url}/state", timeout=30)
        resp.raise_for_status()
        return resp.json()["state"]

    def close(self) -> None:
        """No-op — REST client has no persistent connection to close."""
        pass
