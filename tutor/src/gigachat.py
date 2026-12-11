"""GigaChat JSON client and OAuth token cache."""
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[2]


class GigaChatFormatError(ValueError):
    """The API responded but did not return the requested JSON."""


class GigaChat:
    model = "GigaChat-2-Pro"

    def __init__(self, root=ROOT):
        self.env_path = root / ".env"
        self.settings = {**dotenv_values(self.env_path), **os.environ}
        self.token = self.settings.get("GIGACHAT_ACCESS_TOKEN")
        self.tokens = 0
        self.tls = ssl.create_default_context()
        certificate = root / "gigachat-ca.pem"
        if certificate.is_file():
            self.tls.load_verify_locations(cafile=str(certificate))
        else:
            # Older topic branches can read the shared certificate from main.
            data = subprocess.check_output(
                ["git", "show", "main:gigachat-ca.pem"], cwd=root, stderr=subprocess.PIPE
            )
            blocks = re.findall(rb"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", data, re.S)
            self.tls.load_verify_locations(cadata=b"\n".join(blocks).decode("ascii"))

    def _request(self, url, body, headers):
        request = Request(url, body, {"Accept": "application/json", **headers})
        with urlopen(request, context=self.tls, timeout=30) as response:
            return json.load(response)

    def _refresh(self):
        key = self.settings.get("GIGACHAT_AUTH_KEY")
        if not key:
            raise RuntimeError("Заполните GIGACHAT_AUTH_KEY в .env.")
        data = self._request(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            urlencode({"scope": self.settings.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")}).encode(),
            {"Authorization": "Basic " + key.removeprefix("Basic "), "RqUID": str(uuid4()),
             "Content-Type": "application/x-www-form-urlencoded"},
        )
        self.token = data["access_token"]
        set_key(str(self.env_path), "GIGACHAT_ACCESS_TOKEN", self.token)

    def ask(self, instruction, context, *, required=None):
        body = json.dumps({
            "model": self.model, "temperature": 0.1, "max_tokens": 1500,
            "messages": [{"role": "system", "content": instruction + " Верни только объект JSON."},
                         {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
        }).encode()
        for attempt in range(2):
            content = self._generate(body)
            decoder = json.JSONDecoder()
            for match in re.finditer(r"\{", content):
                try:
                    result, _ = decoder.raw_decode(content[match.start():])
                except json.JSONDecodeError:
                    continue
                if isinstance(result, dict) and (required is None or result.get(required)):
                    return result
            # Retry once if the model ignored the requested output format.
        raise GigaChatFormatError("GigaChat не вернул JSON-объект.")

    def _generate(self, body):
        for attempt in range(2):
            if not self.token:
                self._refresh()
            try:
                response = self._request(
                    "https://api.giga.chat/v1/chat/completions", body,
                    {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
                )
                self.tokens += response.get("usage", {}).get("total_tokens", 0)
                return response["choices"][0]["message"]["content"]
            except HTTPError as error:
                if error.code != 401 or attempt:
                    raise
                self.token = None
