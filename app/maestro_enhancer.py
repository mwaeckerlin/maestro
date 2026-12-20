"""The prompt enhancement with the language model, thinking level and token limit the user chooses.

Upstream's enhancement (llm_service.enhance_prompt) asks for 512 tokens for a
video prompt and sends a remote model no thinking control: llm_service drops
enable_thinking from an OpenAI-compatible request (_finalize_payload). A model
that thinks first, as the reasoning model of a LiteLLM purpose does, spends the
512 tokens on its thinking, and the route answered 200 with an empty prompt,
which the interface put in place of the user's prompt. bin/upstream-patch.py
has _llm_enhance_prompt_payload of launch.py check the request's choice with
`validate`, hand its load of the model to `enhancer` instead of running it, and
call `enhancer` instead of llm_service.enhance_prompt:

- The choice is that of Write Song (app/maestro_song_writer.py): the model
  (Remote and OpenAI: the configured one and every model the provider lists),
  the thinking level (default, off, low, medium, high) and Max tokens, whose
  default the setting enhance_max_tokens sets, DEFAULT_MAX_TOKENS without it.
  The enhancement model of Settings, enhance_llm_model_id, is a local model:
  upstream's captured_settings (services/studio_enhancement.py) runs the
  enhancement with it on the local provider and enhance_llm_device, whatever
  llm_provider names, so the choices are those of the local provider then.
  Where the user chooses no other model than the configured one, the requests
  go to the model upstream loads, which the enhancer of a video model
  (raw_enhancer_mode) replaces.
- Every request of the enhancement asks for Max tokens in total: the answer
  length upstream asks for, at most Max tokens, and the rest for thinking. An
  OpenAI-compatible provider receives the total as max_tokens and the thinking
  level as reasoning_effort, "off" as none, as for Write Song. Where the user
  named no Max tokens, a request for which upstream asks more, answer and
  thinking budget together, keeps upstream's total.
- At the model's own thinking (default), a request upstream sends with
  enable_thinking False keeps the thinking room: llm_service would set the
  thinking budget to 0, and a remote model, which receives no switch, thinks
  anyway. A local model, which honours the switch, keeps upstream's choice for
  that task and receives Max tokens for the answer. Upstream's True and None
  stay as they are.
- An enhancement whose last request stopped at the limit ends in 422
  enhance.truncated, one that returns an empty prompt in 502 enhance.empty,
  each with a sentence and the figures of the request. The speech writer keeps
  a draft cut at the limit, as upstream does, with upstream's warning.
- A provider that cannot be reached, refuses or does not answer within the read
  timeout ends in the codes of Write Song with the prefix enhance.
- The model is loaded in the same call as the requests and stays loaded until
  the enhancement is done (maestro_model_gate.with_model); where other requests
  change it each time in between, the enhancement ends in enhance.model_changed.

Limitation: Anthropic's streamed answer carries no stop_reason llm_service
keeps. Inside upstream's interactive slot llm_service streams, so a cut
Anthropic answer there passes as complete, or ends in enhance.empty where no
text came back; the queued enhancement does not stream, and there its
stop_reason max_tokens ends in enhance.truncated.
"""
import threading
from typing import NamedTuple

import maestro_model_gate
import maestro_song_writer as writer
from maestro_song_writer import Purpose, SongWriterError

# The default of enhance_max_tokens: thinking plus a prompt. Upstream gives a
# local writer that thinks 8192 tokens of thinking for a prompt; a remote Qwen
# 35B-A3B wrote 784 tokens in 31 s, so 8192 tokens take about 330 s, below the
# default 600 s of services.llm_timeout_seconds. Without a Max tokens of the
# user, a request upstream gives more, as the speech writer's 2048 tokens and
# 16384 of thinking, keeps upstream's limit.
DEFAULT_MAX_TOKENS = 8192
PURPOSE = Purpose("enhance", "the prompt enhancement", "enhance the prompt again", "enhance_max_tokens",
                  DEFAULT_MAX_TOKENS, answer_length=False)
# the answer length of llm_service.generate and generate_streaming where a caller names none
ANSWER_TOKENS = {"generate": 256, "generate_streaming": 512}

# the choice of the enhancement that runs in this thread, and the figures of its last request
_state = threading.local()
_hook_lock = threading.Lock()


def _settings(services):
    """The settings the enhancement runs with: Maestro's settings with upstream's captured_settings on top.

    captured_settings (services/studio_enhancement.py) is what upstream's
    enhancement context runs with; where enhance_llm_model_id names a model, it
    is the local provider with that model and enhance_llm_device instead of the
    configured provider. Settings it does not capture, such as
    enhance_max_tokens, stay.
    """
    from services.studio_enhancement import captured_settings
    return {**services, **captured_settings(services)}


def options(services):
    """What the enhancement settings offer, with the defaults they start from."""
    return writer.options(_settings(services), PURPOSE)


class Request(NamedTuple):
    """One enhancement: the choice `validate` checked, and whether the user named Max tokens.

    Where the choice names no other model than the configured one
    (choice.chosen), the requests go to the model upstream loads, which a
    model's own enhancer replaces.
    """

    choice: writer.Choice
    # True where the request names Max tokens; otherwise a request upstream
    # gives a higher limit keeps it
    limited: bool


def validate(body, services):
    """The choice of one enhancement, checked before upstream loads the model."""
    return Request(writer.validate(body, _settings(services), purpose=PURPOSE), body.get("max_tokens") is not None)


def _llm_service():
    llm_service = writer._llm_service()
    with _hook_lock:
        if not getattr(llm_service, "_maestro_enhancer", False):
            _hook(llm_service)
    return llm_service


def _hook(llm_service):
    """Give every request of an enhancement's thread the choice.

    enhance_prompt and the writers it calls reach the model through the module's
    generate, which calls generate_streaming in upstream's interactive slot;
    both are wrapped, and a request adjusted once passes the inner call as it is.
    """
    for name in ("generate", "generate_streaming"):
        original = getattr(llm_service, name, None)
        if not callable(original):
            raise RuntimeError(f"services.llm_service has no {name}, which the prompt enhancement wraps")
        setattr(llm_service, name, _with_choice(original, llm_service, ANSWER_TOKENS[name]))
    llm_service._maestro_enhancer = True


def _with_choice(original, llm_service, answer_tokens):
    def generate(*args, **kwargs):
        choice = getattr(_state, "choice", None)
        if choice is None or getattr(_state, "adjusting", False):
            return original(*args, **kwargs)
        arguments, fields, per_request = _arguments(choice, getattr(_state, "limited", True), kwargs, answer_tokens, llm_service)
        model = choice.model if choice.chosen else (getattr(llm_service, "_model_id", None) or choice.model)
        _state.adjusting = True
        writer._thread.provider_fields = {**fields, "model": model}
        writer._thread.metrics = {}
        writer._thread.anthropic_answer = None
        try:
            return original(*args, **arguments)
        finally:
            _state.metrics = {**dict(writer._thread.metrics),
                              **writer._anthropic_figures(writer._thread.anthropic_answer, per_request)}
            writer._thread.provider_fields = None
            writer._thread.anthropic_answer = None
            _state.adjusting = False
    return generate


def _arguments(choice, limited, kwargs, answer_tokens, llm_service):
    """The arguments of one request of the enhancement, the provider fields of its choice and its own choice.

    `limited` is False where the user named no Max tokens: a request upstream
    gives more tokens than Max tokens keeps upstream's limit.
    """
    answer = kwargs.get("max_new_tokens", answer_tokens)
    total = choice.max_tokens
    if not limited:
        upstream = answer + (kwargs.get("thinking_budget", 0) if kwargs.get("enable_thinking") is not False else 0)
        total = max(total, upstream)
    per_request = choice._replace(max_tokens=total, answer_tokens=min(answer, total))
    reasoning, fields = writer._reasoning_arguments(per_request, llm_service)
    if kwargs.get("json_schema") is not None or (
            choice.provider == "local" and choice.reasoning == "default" and kwargs.get("enable_thinking") is False):
        # llm_service turns thinking off for a JSON schema, and upstream turns
        # it off for a local model at this task: the answer gets the whole limit
        return {**kwargs, "max_new_tokens": total, "thinking_budget": 0}, fields, per_request
    arguments = {**kwargs, **reasoning}
    if "enable_thinking" not in reasoning and kwargs.get("enable_thinking") is False:
        # upstream's False would set the thinking budget to 0 in llm_service,
        # while a remote model, which receives no switch, thinks anyway
        arguments["enable_thinking"] = None
    return arguments, fields, per_request


def _check(result, metrics, choice, speech):
    finish_reason = str(metrics.get("finish_reason") or "unknown")
    figures = {"model": choice.model, "reasoning": choice.reasoning}
    text = str(result or "").strip()
    if metrics.get("truncated") and (not text or not speech):
        limit = metrics.get("request_max_tokens") or choice.max_tokens
        thinking = metrics.get("reasoning_tokens")
        spent = f", {thinking} of them for thinking," if isinstance(thinking, int) else ""
        raise SongWriterError(
            422, "enhance.truncated",
            f"The model stopped at its limit of {limit} tokens{spent} before the prompt was complete. "
            "Raise Max tokens or lower Thinking, then enhance the prompt again.",
            max_tokens=limit, reasoning_tokens=thinking, answer_tokens=metrics.get("answer_tokens"),
            finish_reason=finish_reason, **figures,
        )
    if not text:
        raise SongWriterError(
            502, "enhance.empty",
            "The model answered with an empty prompt. Enhance the prompt again, or choose another model or thinking level.",
            finish_reason=finish_reason, **figures,
        )


def enhancer(request, load):
    """llm_service.enhance_prompt for one enhancement, with the Request `validate` returned.

    `load`, upstream's _ensure_llm_loaded with its arguments, loads the model in
    the same call, and the model stays loaded until the enhancement is done.
    """
    llm_service = _llm_service()
    choice = request.choice

    def enhance(**arguments):
        def call():
            _state.choice, _state.limited, _state.metrics = choice, request.limited, {}
            try:
                result = llm_service.enhance_prompt(**arguments)
            except Exception as error:
                failure = writer._request_failure(error, choice, llm_service, PURPOSE)
                if failure is None:
                    raise
                raise failure from error
            finally:
                _state.choice = None
            # upstream's speech writer: an audio enhancement with a speech mode
            speech = arguments.get("mode") == "audio" and bool(arguments.get("tts_enhance_mode"))
            _check(result, _state.metrics, choice, speech)
            return result

        try:
            return maestro_model_gate.with_model(llm_service, load, call)
        except maestro_model_gate.ModelChanged as error:
            raise SongWriterError(
                503, "enhance.model_changed",
                f"Other requests changed the language model {error.attempts} times before this enhancement could "
                "start. Enhance the prompt again.",
                attempts=error.attempts, model=choice.model, reasoning=choice.reasoning,
            ) from error

    return enhance
