from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional
from urllib import error, request


@dataclass(slots=True)
class OpenAICompatibleClient:
    base_url: str
    model: Optional[str] = None
    api_key: Optional[str] = None
    timeout: float = 15.0

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str:
        endpoint = self._resolve_endpoint(self.base_url)
        payload = {
            "model": self.model or "default",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"LLM 请求失败: HTTP {exc.code} {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"LLM 请求失败: {exc.reason}") from exc

        return self._extract_text(body)

    def _resolve_endpoint(self, base_url: str) -> str:
        stripped = base_url.rstrip("/")
        if stripped.endswith("/chat/completions"):
            return stripped
        if stripped.endswith("/v1"):
            return f"{stripped}/chat/completions"
        return f"{stripped}/v1/chat/completions"

    def _extract_text(self, response_body: str) -> str:
        payload = json.loads(response_body)
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError("LLM 响应中缺少 choices。")

        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
            ]
            joined = "\n".join(part for part in text_parts if part)
            if joined.strip():
                return joined.strip()

        text = choices[0].get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()

        raise RuntimeError("LLM 响应中未找到可用文本内容。")
