#!/usr/bin/env python3
"""llm_clients.py - Pre-CLI `gpt-6.3-astra` Compiler & Strict Zero-Vision `vLLM Qwen4-35B-A3B` Runtime Client.

Enforces the strict two-phase modality boundary:
1. `AstraPreCLICompiler`: May ONLY be invoked during `t=0` scene compilation (`seal()` permanently disables vision).
2. `PureTextVLLMClient`: Talks to local `vLLM` (`Qwen/Qwen4-35B-A3B` launched with `--limit-mm-per-prompt '{"image":0,"video":0}'`),
   asserts zero image/multimodal content in every request, and streams SSE to record exact TTFT (ms) and Total Latency (ms).
"""
import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import openai
import PIL.Image


def load_openai_api_keys() -> List[str]:
    keys: List[str] = []
    env_k = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_k:
        keys.append(env_k)
    for kf in (
        os.environ.get("OPENAI_API_KEY_FILE", ""),
        os.environ.get("OPENAI_API_KEY_BACKUP_FILE", ""),
    ):
        if kf and os.path.exists(kf):
            with open(kf, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val and val not in keys:
                keys.append(val)
    if not keys:
        raise RuntimeError("Missing OPENAI_API_KEY (or OPENAI_API_KEY_FILE) environment variable")
    return keys


def load_openai_api_key() -> str:
    return load_openai_api_keys()[0]


class AstraPreCLICompiler:
    """Strictly t=0 Pre-CLI Scene & Object Handle Compiler powered by OpenAI `gpt-6.3-astra`."""

    def __init__(self, model: str = "gpt-6.3-astra", base_url: Optional[str] = None) -> None:
        self._api_keys = load_openai_api_keys()
        self._key_idx = 0
        self._base_url = base_url
        self._client = self._make_client(self._api_keys[0])
        self.model = model
        self._sealed = False
        self.calls_made = 0
        self.compile_latency_ms = 0.0
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_cost_usd = 0.0

    def _make_client(self, api_key: str) -> Any:
        kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": 90.0}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return openai.OpenAI(**kwargs)

    def _failover_key(self) -> bool:
        if self._key_idx + 1 < len(self._api_keys):
            self._key_idx += 1
            self._client = self._make_client(self._api_keys[self._key_idx])
            return True
        return False

    def seal(self) -> None:
        """Permanently lock out vision compilation for the remainder of the episode."""
        self._sealed = True

    @property
    def is_sealed(self) -> bool:
        return self._sealed

    def compile_rgb_scene(self, image_rgb: np.ndarray, prompt: str) -> Dict[str, Any]:
        if self._sealed:
            raise RuntimeError("MODALITY_FIREWALL_VIOLATION: AstraPreCLICompiler called after t=0 seal!")
        buf = io.BytesIO()
        PIL.Image.fromarray(np.asarray(image_rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"

        t0 = time.perf_counter()
        # Automatic failover to backup API key on 401/429/quota errors (never logs keys!)
        resp = None
        last_err: Optional[Exception] = None
        for _attempt in range(len(self._api_keys) + 1):
            try:
                try:
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                ],
                            }
                        ],
                        reasoning_effort="low",
                    )
                except Exception as e_low:
                    err_s = str(e_low).lower()
                    if any(tok in err_s for tok in ("429", "401", "quota", "insufficient_quota", "rate_limit", "invalid_api_key", "billing")):
                        raise
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                ],
                            }
                        ],
                    )
                break
            except Exception as e_api:
                last_err = e_api
                if not self._failover_key():
                    raise
        if resp is None and last_err is not None:
            raise last_err
        self.compile_latency_ms = (time.perf_counter() - t0) * 1000.0
        self.calls_made += 1
        u = getattr(resp, "usage", None)
        p_tok = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
        c_tok = int(getattr(u, "completion_tokens", 0) or 0) if u else 0
        p_det = getattr(u, "prompt_tokens_details", None) if u else None
        c_det = getattr(u, "completion_tokens_details", None) if u else None
        cached_tok = int(getattr(p_det, "cached_tokens", 0) or 0) if p_det else 0
        reas_tok = int(getattr(c_det, "reasoning_tokens", 0) or 0) if c_det else 0
        # Official gpt-6.3-astra standard short-context pricing: $8/1M uncached input, $0.40/1M cached input, $40/1M output
        call_cost = (
            max(0, p_tok - cached_tok) * 8.0e-6
            + cached_tok * 0.40e-6
            + c_tok * 40.0e-6
        )
        self.total_prompt_tokens += p_tok
        self.total_cached_tokens += cached_tok
        self.total_completion_tokens += c_tok
        self.total_reasoning_tokens += reas_tok
        self.total_cost_usd += call_cost
        raw_text = (resp.choices[0].message.content or "").strip()
        return {
            "raw_text": raw_text,
            "parsed": extract_json_payload(raw_text),
            "latency_ms": round(self.compile_latency_ms, 2),
            "model": self.model,
            "usage": {
                "prompt_tokens": p_tok,
                "cached_tokens": cached_tok,
                "completion_tokens": c_tok,
                "reasoning_tokens": reas_tok,
                "cost_usd": round(call_cost, 6),
            },
        }


class AstraSparseCompiler(AstraPreCLICompiler):
    """Hardware-gated Pre-CLI + Event-Triggered Sparse Re-compiler & Self-Auditor (`gpt-6.3-astra`).

    Modality Firewall Guarantees:
    1. `compile_t0_scene(...)` executes ONCE at t=0 and permanently calls `seal()`.
    2. Sparse runtime vision calls (`2-TRAP` recovery, 3D-spill placement verify, or pre-`done`
       self-audit) are strictly capped by `max_sparse_recompiles`, unsealing for a single snapshot
       and immediately re-sealing in `finally:`.
    """

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        base_url: Optional[str] = None,
        max_sparse_recompiles: int = 4,
    ) -> None:
        super().__init__(model=model, base_url=base_url)
        self.t0_calls = 0
        self.sparse_recompiles = 0
        self.placement_checks = 0
        self.audit_calls = 0
        self.total_vlm_latency_ms = 0.0
        self.max_sparse_recompiles = int(max_sparse_recompiles)

    def compile_t0_scene(self, image_rgb: np.ndarray, prompt: str) -> Dict[str, Any]:
        if self.calls_made > 0:
            raise RuntimeError("MODALITY_FIREWALL: t=0 scene already compiled")
        try:
            res = self.compile_rgb_scene(image_rgb, prompt)
            self.t0_calls += 1
            self.total_vlm_latency_ms += self.compile_latency_ms
            return res
        finally:
            self.seal()

    def compile_sparse_on_double_trap(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        consecutive_traps: int,
    ) -> Dict[str, Any]:
        if consecutive_traps < 2:
            raise RuntimeError(
                f"FIREWALL_LOCKED: sparse re-compilation requires consecutive_traps>=2 (got {consecutive_traps})"
            )
        if self.sparse_recompiles >= self.max_sparse_recompiles:
            raise RuntimeError(
                f"SPARSE_QUOTA_EXHAUSTED: used {self.sparse_recompiles}/{self.max_sparse_recompiles}"
            )
        self._sealed = False
        try:
            res = self.compile_rgb_scene(image_rgb, prompt)
            self.sparse_recompiles += 1
            self.total_vlm_latency_ms += self.compile_latency_ms
            return res
        finally:
            self.seal()

    def compile_sparse_placement_check(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        anomaly_detected: bool,
    ) -> Dict[str, Any]:
        """Hardware-gated 1-frame visual check triggered ONLY by a non-visual 3D depth-diff placement anomaly."""
        if not anomaly_detected:
            raise RuntimeError("FIREWALL_LOCKED: placement check requires a physical 3D depth-diff anomaly")
        if self.sparse_recompiles >= self.max_sparse_recompiles:
            raise RuntimeError(
                f"SPARSE_QUOTA_EXHAUSTED: used {self.sparse_recompiles}/{self.max_sparse_recompiles}"
            )
        self._sealed = False
        try:
            res = self.compile_rgb_scene(image_rgb, prompt)
            self.sparse_recompiles += 1
            self.placement_checks += 1
            self.total_vlm_latency_ms += self.compile_latency_ms
            return res
        finally:
            self.seal()

    def compile_sparse_audit(
        self,
        image_rgb: np.ndarray,
        prompt: str,
    ) -> Dict[str, Any]:
        """Hardware-gated 1-frame pre-`done` in-episode visual self-audit; immediately re-seals vision."""
        if self.sparse_recompiles >= self.max_sparse_recompiles:
            raise RuntimeError(
                f"SPARSE_QUOTA_EXHAUSTED: used {self.sparse_recompiles}/{self.max_sparse_recompiles}"
            )
        self._sealed = False
        try:
            res = self.compile_rgb_scene(image_rgb, prompt)
            self.sparse_recompiles += 1
            self.audit_calls += 1
            self.total_vlm_latency_ms += self.compile_latency_ms
            return res
        finally:
            self.seal()


def extract_json_payload(text: str) -> Any:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # Locate outermost {...} or [...]
        for open_c, close_c in [("{", "}"), ("[", "]")]:
            i = cleaned.find(open_c)
            j = cleaned.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return json.loads(cleaned[i : j + 1])
                except Exception:
                    pass
        raise ValueError(f"Could not parse JSON from: {text[:300]}")


@dataclass
class CLIStepDecision:
    command: str
    raw_output: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int


class PureTextVLLMClient:
    """Strict 0-vision runtime CLI caller backed by local vLLM serving `Qwen/Qwen4-35B-A3B`."""

    def __init__(
        self,
        system_prompt: str,
        base_url: str = "http://127.0.0.1:8001/v1",
        model: str = "Qwen/Qwen4-35B-A3B",
        api_key: str = "EMPTY",
        max_tokens: int = 96,
    ) -> None:
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
        self.model = model
        self.max_tokens = max_tokens
        self.messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        self._extra_body_supported: Optional[bool] = None

    def _assert_zero_vision(self) -> None:
        for m in self.messages:
            content = m.get("content")
            if not isinstance(content, str):
                raise RuntimeError(f"ZERO_VISION_FIREWALL: non-string content in runtime LLM messages: {type(content)}")

    def trim_history(self, keep_tail: int = 4) -> None:
        """Compact conversation history after sparse DOM refresh while preserving valid user/assistant alternation."""
        if len(self.messages) <= 1 + keep_tail:
            return
        sys_msg = self.messages[0]
        tail = self.messages[-keep_tail:] if keep_tail > 0 else []
        while tail and tail[0].get("role") != "user":
            tail = tail[1:]
        self.messages = [sys_msg] + tail

    def step_cli(self, terminal_obs: str) -> CLIStepDecision:
        self.messages.append({"role": "user", "content": terminal_obs})
        self._assert_zero_vision()

        extra_body: Dict[str, Any] = {
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        }

        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        chunks: List[str] = []
        prompt_toks = 0
        comp_toks = 0

        def _run_stream(use_extra: bool) -> None:
            nonlocal ttft_ms, prompt_toks, comp_toks
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": self.messages,
                "temperature": 0.0,
                "max_tokens": max(self.max_tokens, 256),
                "stop": ["\n$ ", "\nSTDOUT:", "\nSTDERR:"],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if use_extra:
                kwargs["extra_body"] = extra_body
            stream = self._client.chat.completions.create(**kwargs)
            for event in stream:
                if getattr(event, "usage", None) is not None:
                    prompt_toks = int(getattr(event.usage, "prompt_tokens", 0) or 0)
                    comp_toks = int(getattr(event.usage, "completion_tokens", 0) or 0)
                if not event.choices:
                    continue
                delta = event.choices[0].delta
                piece = getattr(delta, "content", None) or ""
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(piece)
                    joined = "".join(chunks)
                    # Never early-break inside an unclosed <think> block or right after opening ``` fence!
                    if "<think>" in joined and "</think>" not in joined:
                        continue
                    cleaned_so_far = strip_think_tags(joined).lstrip("\n")
                    lines_so_far = [ln.strip() for ln in cleaned_so_far.split("\n")]
                    if len(lines_so_far) >= 2:
                        first_non_fence = next((ln for ln in lines_so_far[:-1] if ln and not ln.startswith("```")), "")
                        if first_non_fence:
                            break

        if self._extra_body_supported is False:
            _run_stream(False)
        else:
            try:
                _run_stream(True)
                self._extra_body_supported = True
            except Exception:
                chunks.clear()
                ttft_ms = None
                t0 = time.perf_counter()
                self._extra_body_supported = False
                _run_stream(False)

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms

        raw_out = "".join(chunks)
        cmd = parse_single_cli_line(raw_out)
        # Append clean canonical command to conversation so prefix KV-cache stays compact & drift-free
        self.messages.append({"role": "assistant", "content": cmd})
        if comp_toks == 0:
            comp_toks = max(1, len(cmd.split()))
        return CLIStepDecision(
            command=cmd,
            raw_output=raw_out,
            ttft_ms=round(ttft_ms, 2),
            total_ms=round(total_ms, 2),
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
        )


def strip_think_tags(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text


_KNOWN_CLI_VERBS = (
    "grasp_vec",
    "rim_vec",
    "push_vec",
    "carry_vec",
    "move_vec",
    "release_vec",
    "twist_vec",
    "tilt_vec",
    "park",
    "probe_vec",
    "probe_contact",
    "recompile_dom",
    "cal_vision",
    "status",
    "ls",
    "done",
    "exit",
    "quit",
)


def parse_single_cli_line(raw: str) -> str:
    cleaned = strip_think_tags(raw).strip()
    fence = re.search(r"```(?:bash|sh|text)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    fallback: Optional[str] = None
    for line in cleaned.splitlines():
        s = line.strip().strip("`").strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("$ "):
            s = s[2:].strip()
        if fallback is None:
            fallback = s
        first_tok = s.split()[0].lstrip("+$ ").lower() if s.split() else ""
        if first_tok in _KNOWN_CLI_VERBS:
            return s
    return fallback or "status"
