"""The song writer of Write Song with the language model, thinking level and token limit the user chooses.

Upstream asks the language model for a song with max_tokens 1024 (1536 for
MiniMax Music3) and leaves the thinking to the model. A model that thinks first
spends that limit on its thinking, stops with finish_reason "length" and leaves
the song empty or cut. bin/upstream-patch.py has both song writers of
launch.py, Write Song and the Director's music track, check the request with
`validate` before upstream loads the model, and call `writer` instead of
llm_service.generate:

- The request's limit is Max tokens, at least the answer length upstream asks
  for. An OpenAI-compatible provider receives only this total as max_tokens,
  and the model divides it between thinking and the song; only Local receives
  a separate thinking budget.
- The user chooses the model (Remote and OpenAI: the configured one and every
  model the provider lists in /v1/models for Maestro's key, the same list the
  panel offers; Local and Anthropic: the configured one), the thinking level
  (default, off, low, medium, high) and Max tokens. Without a choice the
  configured model, the model's own thinking and the setting
  `song_writer_max_tokens` apply.
- An OpenAI-compatible provider receives the thinking level as
  `reasoning_effort`, "off" as `none`.
- A song the model stopped at the limit (finish_reason "length", or Anthropic's
  stop_reason "max_tokens"), an answer without [STYLE] or [LYRICS], a model
  that does not answer within the read timeout (services.llm_timeout_seconds,
  app/maestro_llm_timeout.py), a provider that cannot be reached and a
  provider that refuses the request end in SongWriterError with a code and
  the figures of the request, and so do a choice the writer does not
  offer, a list of models it cannot read and a provider without a model. The
  part of a song the model wrote before the limit is not returned.
- A local model that never thinks (disable_thinking) receives Max tokens for
  the song at every thinking level.
- The model is loaded in the same call as the song's request and stays loaded
  until the song is written; where other requests change it each time between
  the load and the request, the song ends in song_writer.model_changed.

The choice, its check and the errors of a request the provider did not answer
serve the prompt enhancement as well (app/maestro_enhancer.py): a Purpose
names the codes, the sentences and the setting of the default Max tokens;
SONG is the song writer's.
"""
import math
import re
import threading
from typing import NamedTuple
from urllib.parse import urlparse

from fastapi import HTTPException

import maestro_llm_timeout
import maestro_model_gate

MAX_TOKENS_SETTING = "song_writer_max_tokens"
# The default of song_writer_max_tokens: thinking plus a complete song. Measured
# on a remote Qwen 35B-A3B: 784 answer tokens in 31 s, so 12288 tokens take
# about 490 s, below the default 600 s of services.llm_timeout_seconds.
DEFAULT_MAX_TOKENS = 12288
REASONING = ("default", "off", "low", "medium", "high")
# OpenAI-compatible providers, which receive reasoning_effort
OPENAI_COMPATIBLE = ("remote", "openai")
# a local model whose highest reasoning level is called xhigh (Qwen3.8)
LOCAL_EFFORT_FALLBACK = {"high": "xhigh"}
# the longest value of the request or the provider's answer an error repeats
ECHO = 256
# where llm_service sends a request to Anthropic
ANTHROPIC_MESSAGES = "https://api.anthropic.com/v1/messages"

_thread = threading.local()
_hook_lock = threading.Lock()


class _Detail(dict):
    """The detail of a SongWriterError: code, sentence and figures, which reads as its sentence as text.

    Upstream's enhancement slot keeps str(detail) in the writer's draft history.
    """

    def __str__(self):
        return self["message"]


class SongWriterError(HTTPException):
    """A song the writer could not deliver: HTTP status, code, sentence and figures."""

    def __init__(self, status_code, code, message, **params):
        super().__init__(status_code=status_code, detail=_Detail(code=code, message=message, params=params))
        self.code = code
        self.message = message
        self.params = params

    def __str__(self):
        return self.message


class Choice(NamedTuple):
    """One song request: the provider, the chosen model, thinking level and limits."""

    provider: str
    model: str
    reasoning: str
    max_tokens: int
    answer_tokens: int
    instrumental: bool
    # whether the request names another model than the configured one
    chosen: bool = False


class Purpose(NamedTuple):
    """What a choice is for: its codes, the words of its sentences and its settings."""

    # the first part of every code, as in song_writer.truncated
    prefix: str
    # who lists the models and thinking levels, as in «the song writer lists»
    lister: str
    # what the user does once the cause is removed, as in «write the song again»
    again: str
    # the services setting of the default Max tokens, and that default
    setting: str
    default_max_tokens: int
    # whether the caller names the length of the answer (max_new_tokens), the least Max tokens
    answer_length: bool = True


SONG = Purpose("song_writer", "the song writer", "write the song again", MAX_TOKENS_SETTING, DEFAULT_MAX_TOKENS)


def _llm_service():
    from services import llm_service

    # song writers run side by side in threads of the pool of maestro_off_loop
    with _hook_lock:
        if not getattr(llm_service, "_maestro_song_writer", False):
            _hook(llm_service)
    return llm_service


def _hook(llm_service):
    """Give the requests of a song writer's thread their fields and keep their figures.

    generate() builds the request, records it and builds its completion figures
    in these three functions, and calls them by name, so the wrappers see every
    request, streaming or not, and nothing else of llm_service changes.
    """
    for name in ("_finalize_payload", "_build_generation_metrics", "record_payload"):
        if not callable(getattr(llm_service, name, None)):
            raise RuntimeError(f"services.llm_service has no {name}, which the song writer wraps")
    if not callable(getattr(getattr(llm_service, "requests", None), "post", None)):
        raise RuntimeError("services.llm_service has no requests.post, which the song writer reads Anthropic's answer from")
    finalize = llm_service._finalize_payload
    build_metrics = llm_service._build_generation_metrics
    record = llm_service.record_payload

    def finalize_payload(payload):
        fields = getattr(_thread, "provider_fields", None)
        if fields is None or llm_service._provider not in OPENAI_COMPATIBLE:
            return finalize(payload)
        _thread.recorded_model = fields["model"]
        try:
            return finalize({**payload, **{key: value for key, value in fields.items() if key != "model"}})
        finally:
            _thread.recorded_model = None

    def record_payload(payload, *args, model_id=None, **kwargs):
        # finalize names the loaded model, which requests beside this one share;
        # the request and its record carry the chosen one
        model = getattr(_thread, "recorded_model", None)
        if model:
            payload, model_id = {**payload, "model": model}, model
        return record(payload, *args, model_id=model_id, **kwargs)

    def build_generation_metrics(**figures):
        metrics = build_metrics(**figures)
        fields = getattr(_thread, "provider_fields", None)
        if fields is not None:
            metrics = {**metrics, "model_id": fields["model"]}
            _thread.metrics = metrics
        return metrics

    llm_service._finalize_payload = finalize_payload
    llm_service.record_payload = record_payload
    llm_service._build_generation_metrics = build_generation_metrics
    llm_service.requests = _AnthropicAnswers(llm_service.requests)
    llm_service._maestro_song_writer = True


class _AnthropicAnswers:
    """llm_service's requests module, which keeps the Anthropic answer of a song writer's request.

    llm_service builds no completion figures for Anthropic and returns only the
    text, so the writer reads stop_reason from the answer kept here. Every other
    request, and every request outside a song writer's thread, passes unchanged.

    Limitation: this reads the answer of llm_service's request without
    streaming. llm_service streams only where studio_enhancement.is_cancellable()
    holds, inside the handlers of upstream's _interactive_enhancement_slot, which
    the song writers are not; a streamed answer would carry no stop_reason here.
    """

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def post(self, url, *args, **kwargs):
        response = self._module.post(url, *args, **kwargs)
        if getattr(_thread, "provider_fields", None) is not None and str(url).startswith(ANTHROPIC_MESSAGES):
            _thread.anthropic_answer = response
        return response


def _echo(value):
    """A value as an error repeats it: whole numbers as they are, everything else as shortened text."""
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return (value if isinstance(value, str) else repr(value))[:ECHO]


def _whole(value, minimum=1):
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def default_max_tokens(services, purpose=SONG):
    value = services.get(purpose.setting)
    if value is None:
        return purpose.default_max_tokens
    if not _whole(value):
        raise SongWriterError(
            500, f"{purpose.prefix}.invalid_setting",
            f"The administrator's default for Max tokens (services.{purpose.setting}) is not a whole number "
            "of at least 1. Enter Max tokens yourself, or ask the administrator to correct it.",
            setting=f"services.{purpose.setting}", value=_echo(value),
        )
    return value


def reasoning_choices(provider):
    # Maestro's Anthropic request carries no reasoning setting
    return ("default",) if provider == "anthropic" else REASONING


def _address(url):
    # scheme, host, port and path of an address, without credentials or query
    try:
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.hostname}{f':{parsed.port}' if parsed.port else ''}{parsed.path}"
    except Exception:
        return None


def _models(provider, services, llm_service, *, listed):
    """The models the song writer offers: the configured one, then those the provider lists.

    The third value is False where the provider's list was asked for and came
    back without a model: get_available_models answers an unreadable list with
    an empty one.
    """
    configured = llm_service.provider_model_id(provider, services)
    models = [configured] if configured else []
    read = True
    if listed and provider in OPENAI_COMPATIBLE:
        found = [model for model in llm_service.get_available_models(
            provider=provider,
            remote_url=llm_service.provider_base_url(provider, services),
            api_key=llm_service.provider_api_key(provider, services),
        ) if model.get("provider") == provider]
        read = bool(found)
        models += [model["id"] for model in found if model["id"] not in models]
    return configured, models, read


def _models_address(provider, services, llm_service):
    try:
        base = llm_service._openai_compatible_server_url(provider, llm_service.provider_base_url(provider, services))
    except Exception:
        return None
    return _address(f"{base}/v1/models")


def options(services, purpose=SONG):
    """What the Write Song panel offers, with the defaults it starts from."""
    llm_service = _llm_service()
    provider = services.get("llm_provider", "local")
    configured, models, _ = _models(provider, services, llm_service, listed=True)
    return {
        "provider": provider,
        "models": models,
        "model": configured,
        "reasoning": list(reasoning_choices(provider)),
        "default_reasoning": "default",
        "max_tokens": default_max_tokens(services, purpose),
    }


def validate(body, services, *, answer_tokens=None, purpose=SONG):
    """The choice of one song request, checked before upstream loads the model.

    `answer_tokens` is upstream's max_new_tokens of the request, taken from the
    body where the caller sent one, and the least Max tokens; a purpose without
    answer_length takes none, and Max tokens needs to be at least 1.
    """
    llm_service = _llm_service()
    provider = services.get("llm_provider", "local")
    requested = body.get("llm_model")
    configured, models, read = _models(provider, services, llm_service, listed=False)
    if requested not in (None, "", configured):
        # only another model than the configured one costs the provider's list
        configured, models, read = _models(provider, services, llm_service, listed=True)
    model = requested or configured
    chosen = model != configured
    if not model and provider != "local":
        raise SongWriterError(
            400, f"{purpose.prefix}.no_model",
            "Choose a model for the selected LLM provider in Settings.",
            provider=provider,
        )
    if model not in models and not read:
        url = _models_address(provider, services, llm_service)
        raise SongWriterError(
            502, f"{purpose.prefix}.models_unreadable",
            f"Maestro cannot read the list of models of the provider{f' at {url}' if url else ''}, so it cannot "
            f"check {_echo(model)}. Check the address and key of the provider in Settings, or choose the configured "
            f"model, then {purpose.again}.",
            provider=provider, url=url, value=_echo(model), allowed=models,
        )
    if model not in models:
        raise SongWriterError(
            400, f"{purpose.prefix}.invalid_model",
            f"Choose one of the language models {purpose.lister} lists.",
            value=_echo(model), allowed=models,
        )
    reasoning = body.get("reasoning")
    if reasoning is None or reasoning == "":
        # 0, false or [] are no level and are refused below
        reasoning = "default"
    allowed = reasoning_choices(provider)
    if reasoning not in allowed:
        raise SongWriterError(
            400, f"{purpose.prefix}.invalid_reasoning",
            f"Choose one of the thinking levels {purpose.lister} lists.",
            value=_echo(reasoning), allowed=list(allowed),
        )
    if purpose.answer_length and not _whole(answer_tokens):
        raise SongWriterError(
            400, f"{purpose.prefix}.invalid_answer_tokens",
            "max_new_tokens, the length of the song, must be a whole number of at least 1.",
            value=_echo(answer_tokens), minimum=1,
        )
    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = default_max_tokens(services, purpose)
    minimum = answer_tokens if purpose.answer_length else 1
    if not _whole(max_tokens, minimum):
        raise SongWriterError(
            400, f"{purpose.prefix}.invalid_max_tokens",
            f"Max tokens must be a whole number of at least {minimum}, the length of the song this music "
            "model asks for." if purpose.answer_length else "Max tokens must be a whole number of at least 1.",
            value=_echo(max_tokens), minimum=minimum,
        )
    return Choice(provider, model, reasoning, max_tokens, minimum, bool(body.get("instrumental")), chosen)


def _reasoning_arguments(choice, llm_service):
    """The arguments of llm_service.generate and the provider fields for one thinking level.

    llm_service sends max_new_tokens plus thinking_budget as max_tokens; only
    Local also receives the thinking budget on its own.
    """
    provider, reasoning, max_tokens, answer_tokens = choice.provider, choice.reasoning, choice.max_tokens, choice.answer_tokens
    entry = llm_service._active_registry_entry() if provider == "local" else {}
    whole = {"max_new_tokens": max_tokens, "thinking_budget": 0, "enable_thinking": False}
    # a local model that never thinks gives the whole limit to the answer at
    # every level: llm_service drops its thinking budget, which would leave
    # the song's length alone as the limit
    if entry.get("disable_thinking"):
        return whole, {}
    # a local model that does not think by default gives the whole limit to the answer
    if reasoning == "default" and entry.get("enable_thinking_by_default") is False:
        return whole, {}
    if reasoning == "off":
        return whole, {"reasoning_effort": "none"} if provider in OPENAI_COMPATIBLE else {}
    arguments = {"max_new_tokens": answer_tokens, "thinking_budget": max_tokens - answer_tokens}
    if reasoning == "default":
        return arguments, {}
    if provider in OPENAI_COMPATIBLE:
        return arguments, {"reasoning_effort": reasoning}
    if provider == "local":
        allowed = entry.get("reasoning_efforts", llm_service._QWEN_REASONING_EFFORTS)
        effort = entry.get("reasoning_effort_aliases", {}).get(reasoning, reasoning)
        if effort not in allowed:
            effort = LOCAL_EFFORT_FALLBACK.get(effort, effort)
        arguments.update(enable_thinking=True, reasoning_effort=effort if effort in allowed else None)
    return arguments, {}


def _request_failure(error, choice, llm_service, purpose=SONG):
    """The SongWriterError for a request the provider did not answer, or None for any other failure."""
    import requests

    cause, seen = error, set()
    while cause is not None and id(cause) not in seen and not isinstance(cause, requests.exceptions.RequestException):
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__
    if cause is None or id(cause) in seen:
        return None
    figures = {"model": choice.model, "reasoning": choice.reasoning, "max_tokens": choice.max_tokens}
    # a streamed answer that stops arriving: requests wraps urllib3's
    # ReadTimeoutError in a ConnectionError while it reads the body
    from urllib3.exceptions import ReadTimeoutError
    stalled = isinstance(cause, requests.exceptions.ConnectionError) and any(
        isinstance(argument, ReadTimeoutError) for argument in cause.args)
    if isinstance(cause, requests.exceptions.ReadTimeout) or stalled:
        # urllib3 names the read timeout where the answer did not start; an
        # answer that stops arriving says only "Read timed out."
        found = re.search(r"read timeout=([0-9.]+)", str(cause))
        seconds = float(found.group(1)) if found else float(maestro_llm_timeout.seconds())
        seconds = int(seconds) if seconds.is_integer() else seconds
        within = f"within {seconds} s"
        return SongWriterError(
            504, f"{purpose.prefix}.timeout",
            f"The language model did not answer {within}. Lower Max tokens or Thinking, or choose a faster model, "
            f"then {purpose.again}.",
            timeout_seconds=seconds, **figures,
        )
    if isinstance(cause, requests.exceptions.ConnectionError):
        try:
            url = _address(llm_service._server_url())
        except Exception:
            url = None
        return SongWriterError(
            502, f"{purpose.prefix}.unreachable",
            f"Maestro cannot reach the language model{f' at {url}' if url else ''}. Check the address of the "
            f"provider in Settings, then {purpose.again}.",
            url=url, **figures,
        )
    response = getattr(cause, "response", None)
    if isinstance(cause, requests.exceptions.HTTPError) and response is not None:
        try:
            answer = response.json()
            refusal = answer.get("error") if isinstance(answer, dict) else None
            refusal = refusal.get("message") if isinstance(refusal, dict) else refusal or answer.get("detail")
        except Exception:
            refusal = None
        refusal = _echo(str(refusal if refusal else response.text or response.reason or "").strip())
        return SongWriterError(
            502, f"{purpose.prefix}.provider_error",
            f"The language model provider refused the request with HTTP {response.status_code}: {refusal}",
            status=response.status_code, provider_message=refusal, **figures,
        )
    return None


def _anthropic_figures(answer, choice):
    """The completion figures of an Anthropic answer that stopped at its limit, otherwise none."""
    if answer is None:
        return {}
    try:
        data = answer.json()
    except Exception:
        return {}
    if not isinstance(data, dict) or data.get("stop_reason") != "max_tokens":
        return {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {"truncated": True, "finish_reason": "max_tokens", "request_max_tokens": choice.max_tokens,
            "answer_tokens": usage.get("output_tokens"), "reasoning_tokens": None}


def _check(raw, metrics, choice, parse):
    finish_reason = str(metrics.get("finish_reason") or "unknown")
    figures = {"model": choice.model, "reasoning": choice.reasoning}
    if metrics.get("truncated"):
        limit = metrics.get("request_max_tokens") or choice.max_tokens
        thinking = metrics.get("reasoning_tokens")
        spent = f", {thinking} of them for thinking," if isinstance(thinking, int) else ""
        raise SongWriterError(
            422, "song_writer.truncated",
            f"The model stopped at its limit of {limit} tokens{spent} before the song was complete. "
            "Raise Max tokens or lower Thinking, then write the song again.",
            max_tokens=limit, reasoning_tokens=thinking, answer_tokens=metrics.get("answer_tokens"),
            finish_reason=finish_reason, **figures,
        )
    # upstream's own reading of the answer; without either section it keeps the
    # whole answer as lyrics
    text = str(raw or "").strip()
    style, lyrics = parse(raw, False)
    missing = [] if style else ["STYLE"]
    if not choice.instrumental and (not lyrics or (not style and lyrics == text)):
        missing.append("LYRICS")
    if missing:
        raise SongWriterError(
            502, "song_writer.no_sections",
            f"The model answered without the {' and '.join(f'[{name}]' for name in missing)} the song needs. "
            "Write the song again, or choose another model.",
            missing=missing, finish_reason=finish_reason, answer_characters=len(text), **figures,
        )


def writer(choice, parse, load=None):
    """llm_service.generate for one song request, with the choice `validate` checked.

    `parse` is upstream's _parse_song_output. Upstream's arguments pass
    through, its max_new_tokens is the choice's answer_tokens. `load`, upstream's
    _ensure_llm_loaded, loads the model in the same call, and the model stays
    loaded until the song is written (maestro_model_gate.with_model).
    """
    llm_service = _llm_service()

    def generate(**arguments):
        if load is None:
            return write(**arguments)
        try:
            return maestro_model_gate.with_model(llm_service, load, lambda: write(**arguments))
        except maestro_model_gate.ModelChanged as error:
            raise SongWriterError(
                503, "song_writer.model_changed",
                f"Other requests changed the language model {error.attempts} times before this song could start. "
                "Write the song again.",
                attempts=error.attempts, model=choice.model, reasoning=choice.reasoning,
            ) from error

    def write(**arguments):
        arguments.pop("max_new_tokens", None)
        reasoning_arguments, fields = _reasoning_arguments(choice, llm_service)
        _thread.provider_fields = {**fields, "model": choice.model}
        _thread.metrics = {}
        _thread.anthropic_answer = None
        try:
            raw = llm_service.generate(**arguments, **reasoning_arguments)
            metrics = {**dict(_thread.metrics), **_anthropic_figures(_thread.anthropic_answer, choice)}
        except Exception as error:
            failure = _request_failure(error, choice, llm_service)
            if failure is None:
                raise
            raise failure from error
        finally:
            _thread.provider_fields = None
            _thread.anthropic_answer = None
        _check(raw, metrics, choice, parse)
        return raw

    return generate
