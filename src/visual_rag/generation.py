"""Provider-configurable answer generation grounded in retrieved evidence."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OpenAICompatibleGenerator:
    """Adapter for providers exposing an OpenAI-compatible chat endpoint."""

    def __init__(self, timeout: int = 90) -> None:
        self.base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", "")
        self.timeout = timeout

        missing = [
            name for name, value in (
                ("LLM_BASE_URL", self.base_url),
                ("LLM_API_KEY", self.api_key),
                ("LLM_MODEL", self.model),
            ) if not value
        ]
        if missing:
            raise ValueError(
                "Set environment variables first: " + ", ".join(missing)
            )

    @staticmethod
    def _image_url(path_value: str) -> str:
        from io import BytesIO
        from PIL import Image

        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"Evidence image not found: {path}")

        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((1280, 1280))
                buffer = BytesIO()
                image.save(
                    buffer, format="JPEG", quality=82, optimize=True
                )
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception as exc:
            raise RuntimeError(
                f"Could not prepare evidence image {path}: {exc}"
            ) from exc

        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            if content.endswith("```"):
                content = content[:-3].strip()

        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end < start:
            raise ValueError(
                "Model response did not contain a JSON object. "
                f"Response excerpt: {content[:500]!r}"
            )

        result = json.loads(content[start:end + 1])
        if not isinstance(result, dict):
            raise ValueError("Model response must be a JSON object.")
        return result

    def generate(
        self,
        question: str,
        evidence: list[dict[str, Any]],
        *,
        include_images: bool = False,
    ) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if not evidence:
            return {
                "answer": "Bukti yang ditemukan belum cukup untuk menjawab.",
                "abstained": True,
                "citations": [],
                "model": self.model,
            }

        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Answer the user's question using only the evidence below. "
                "Do not invent facts. If the evidence is insufficient or "
                "contradictory, abstain. Return only a JSON object with "
                'keys "answer" (string), "abstained" (boolean), and '
                '"citations" (list of evidence IDs such as ["E1"]). '
                "Cite only evidence that directly supports the answer. "
                "Answer in the same language as the question."
            ),
        }]
        valid_ids: dict[str, dict[str, Any]] = {}

        for index, item in enumerate(evidence, start=1):
            evidence_id = f"E{index}"
            valid_ids[evidence_id] = item
            description = (
                f"[{evidence_id}] Document: {item.get('source_filename', '')}\n"
                f"Document ID: {item.get('document_id', '')}\n"
                f"PDF page: {item.get('page_number', '')}\n"
                f"Evidence type: {item.get('evidence_type', '')}\n"
                f"Text: {(item.get('text') or '')[:8000]}"
            )
            content.append({"type": "text", "text": description})

            if include_images and item.get("image_path"):
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": self._image_url(item["image_path"]),
                        "detail": "high",
                    },
                })

        content.append({"type": "text", "text": f"Question: {question}"})
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        request_data = json.dumps(payload).encode("utf-8")
        body = None
        transient_codes = {429, 500, 502, 503, 504}

        for attempt in range(3):
            request = Request(
                f"{self.base_url}/chat/completions",
                data=request_data,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
                if exc.code in transient_codes and attempt < 2:
                    delay = 2 ** (attempt + 1)
                    print(
                        f"Temporary API HTTP {exc.code}; retrying in "
                        f"{delay}s ({attempt + 1}/2)..."
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"Generation API HTTP {exc.code}: {detail}"
                ) from exc
            except URLError as exc:
                if attempt < 2:
                    delay = 2 ** (attempt + 1)
                    print(
                        f"Temporary connection error; retrying in "
                        f"{delay}s ({attempt + 1}/2)..."
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"Could not connect to generation API: {exc}"
                ) from exc

            if not isinstance(body, dict):
                body = {}

            api_error = body.get("error") or {}
            try:
                error_code = int(api_error.get("code", 0))
            except (TypeError, ValueError):
                error_code = 0

            no_choices = not body.get("choices")
            retryable = (
                error_code in transient_codes
                or (no_choices and bool(api_error))
            )

            if retryable and attempt < 2:
                delay = 2 ** (attempt + 1)
                print(
                    f"Temporary provider error; retrying in "
                    f"{delay}s ({attempt + 1}/2)..."
                )
                time.sleep(delay)
                continue

            break

        if not isinstance(body, dict):
            raise RuntimeError("Generation API returned an invalid response.")

        try:
            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                diagnostic = {
                    "response_keys": list(body.keys()),
                    "requested_model": self.model,
                    "returned_model": body.get("model"),
                    "provider": body.get("provider"),
                    "error": body.get("error"),
                    "usage": body.get("usage"),
                }
                raise RuntimeError(
                    "OpenRouter returned no valid choices. Diagnostic: "
                    + json.dumps(diagnostic, ensure_ascii=False)
                )

            choice = choices[0]
            message = choice.get("message") or {}
            if not isinstance(message, dict):
                message = {}

            raw_content = message.get("content")

            if isinstance(raw_content, list):
                raw_content = "\\n".join(
                    part.get("text", "")
                    for part in raw_content
                    if isinstance(part, dict)
                )

            if not isinstance(raw_content, str) or not raw_content.strip():
                diagnostic = {
                    "requested_model": self.model,
                    "returned_model": body.get("model"),
                    "provider": body.get("provider"),
                    "finish_reason": choice.get("finish_reason"),
                    "message_keys": list(message.keys()),
                    "refusal_present": bool(message.get("refusal")),
                    "reasoning_present": bool(message.get("reasoning")),
                    "tool_calls_present": bool(message.get("tool_calls")),
                    "usage": body.get("usage"),
                }
                raise RuntimeError(
                    "OpenRouter returned empty message content. "
                    "Diagnostic: "
                    + json.dumps(diagnostic, ensure_ascii=False)
                )

            result = self._parse_json(raw_content)

        except RuntimeError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not parse generation response: {exc}"
            ) from exc

        answer = str(result.get("answer", "")).strip()
        abstained = bool(result.get("abstained", False))
        requested_ids = result.get("citations", [])
        if not isinstance(requested_ids, list):
            requested_ids = []

        citation_ids = list(dict.fromkeys(
            str(value) for value in requested_ids
            if str(value) in valid_ids
        ))
        citations = [
            {
                "evidence_id": evidence_id,
                **{
                    key: valid_ids[evidence_id].get(key)
                    for key in (
                        "document_id", "source_filename", "source_path",
                        "page_number", "evidence_type", "image_path",
                    )
                },
            }
            for evidence_id in citation_ids
        ]

        if abstained:
            citations = []
        elif not answer or not citations:
            answer = "Bukti yang ditemukan belum cukup untuk menjawab dengan yakin."
            abstained = True
            citations = []

        return {
            "answer": answer,
            "abstained": abstained,
            "citations": citations,
            "model": body.get("model", self.model),
            "requested_model": self.model,
            "usage": body.get("usage", {}),
        }
