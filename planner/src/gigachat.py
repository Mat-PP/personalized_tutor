"""GigaChat-2 REST client with latency and token usage tracking (§ 10.1)."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


class GigaChat2Client:
    """Client for Sber GigaChat-2 API."""

    OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    CHAT_URL = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

    def __init__(
        self,
        repo_root: str | Path = ".",
        model: str = "GigaChat-2",
        scope: str = "GIGACHAT_API_PERS",
        timeout: int = 30,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        load_dotenv(self.repo_root / ".env", override=True)
        load_dotenv(override=True)

        self.auth_key = os.getenv("GIGACHAT_AUTH_KEY", "").strip()
        self.access_token = os.getenv("GIGACHAT_ACCESS_TOKEN", "").strip()
        self.token_expires_at: float = 0.0
        self.model = model
        self.scope = scope
        self.timeout = timeout

        self.last_tokens: int = 0
        self.last_latency_sec: float = 0.0

        ca_file = self.repo_root / "gigachat-ca.pem"
        self.verify: str | bool = str(ca_file) if ca_file.exists() else True

    def _ensure_token(self) -> str:
        now = time.time()
        if self.access_token and (self.token_expires_at == 0.0 or now < self.token_expires_at - 60):
            return self.access_token

        if not self.auth_key:
            raise RuntimeError("GIGACHAT_AUTH_KEY is not configured in .env")

        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(uuid.uuid4()),
            "Authorization": f"Basic {self.auth_key}",
        }
        resp = requests.post(
            self.OAUTH_URL,
            headers=headers,
            data={"scope": self.scope},
            verify=self.verify,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        self.access_token = str(payload["access_token"])
        expires_ms = float(payload.get("expires_at", 0))
        self.token_expires_at = expires_ms / 1000.0 if expires_ms > 1e11 else now + 1500
        return self.access_token

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        t0 = time.perf_counter()
        token = self._ensure_token()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        resp = requests.post(
            self.CHAT_URL,
            headers=headers,
            json=body,
            verify=self.verify,
            timeout=self.timeout,
        )
        if resp.status_code == 401 and self.auth_key:
            self.access_token = ""
            token = self._ensure_token()
            headers["Authorization"] = f"Bearer {token}"
            resp = requests.post(
                self.CHAT_URL,
                headers=headers,
                json=body,
                verify=self.verify,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        data = resp.json()
        self.last_latency_sec = round(time.perf_counter() - t0, 4)
        usage = data.get("usage") or {}
        self.last_tokens = int(usage.get("total_tokens", 0))
        return str(data["choices"][0]["message"]["content"])
