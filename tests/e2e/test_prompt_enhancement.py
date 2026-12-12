"""The prompt enhancement of the image, the button beside the prompt, with the choice of model, thinking and Max tokens.

The harness runs the enhancement route of the image's launch.py, with
upstream's interactive slot, and the real services.llm_service. Its remote
provider is LiteLLM with qwen3:0.6b on Ollama, a model that thinks first,
reached through the relay of fake-llm, which keeps every request Maestro sends.
These tests measure the real model: what the default and each thinking level
send and cost, the chosen model, the token limit, an enhancement stopped at 16
tokens and a read timeout shorter than the enhancement. An empty answer, which
a small model does not give on demand, comes from the fake model below
/empty of fake-llm.
"""
import os
import re
import time

import pytest
import requests
from playwright.sync_api import Page, expect

from conftest import HARNESS_URL, PREFIX, PROXY_URL

FAKE_LLM_URL = os.environ.get("FAKE_LLM_URL", "http://fake-llm:8000")
# the fake model that answers with empty content
EMPTY_MODEL_URL = "http://fake-llm:8000/empty"
APP = PROXY_URL + PREFIX + "/"
ENHANCE_PATH = "/api/v1/llm/enhance-prompt"
ENHANCE = HARNESS_URL + ENHANCE_PATH
# the time the interface has to send the enhancement after the click
REQUEST_SECONDS = 30
OPTIONS = HARNESS_URL + "/api/v1/llm/enhance-prompt/options"
OBSERVED = HARNESS_URL + "/api/v1/e2e/observed"
GENERATION = HARNESS_URL + "/api/v1/e2e/generation"
DEFERRED = HARNESS_URL + "/api/v1/e2e/deferred-enhancement"
# what upstream asks for the speech writer: 2048 tokens and 16384 of thinking
SPEECH_TOKENS = 2048 + 16384
PROMPT = "a red fox runs through fresh snow at dawn"
# qwen3:0.6b on the CPU: an enhancement with high thinking takes minutes
REAL_MODEL_SECONDS = 900
# the default of the setting enhance_max_tokens
DEFAULT_MAX_TOKENS = 8192
# a local model in upstream's setting enhance_llm_model_id; no test loads it
LOCAL_ENHANCER = "e2e/local-enhancer"
# the Max tokens at which the real model stops before the prompt
CUT_TOKENS = 16
TRUNCATED_END = "before the prompt was complete. Raise Max tokens or lower Thinking, then enhance the prompt again."
EMPTY_MESSAGE = "The model answered with an empty prompt. Enhance the prompt again, or choose another model or thinking level."
# upstream's sentence while a generation uses or waits for the GPU
GENERATION_RUNNING = (
    "A generation is already using or waiting for the GPU. AI prompt planning has not started. Add this setup to the "
    "queue and Maestro will run its planner safely when the job reaches the front."
)
CHOICE_KEY = "maestro_prompt_enhancer"


@pytest.fixture(autouse=True)
def fresh_services():
    """Maestro's services settings of the harness, empty records and no running generation for every test."""
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json={}, timeout=10).raise_for_status()
    requests.put(OBSERVED, json={"read_timeout": None}, timeout=10).raise_for_status()
    requests.put(GENERATION, json={"running": False}, timeout=10).raise_for_status()
    requests.delete(FAKE_LLM_URL + "/fake/requests", timeout=10).raise_for_status()
    yield
    requests.put(GENERATION, json={"running": False}, timeout=10).raise_for_status()
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json={}, timeout=10).raise_for_status()
    requests.put(OBSERVED, json={"read_timeout": None}, timeout=10).raise_for_status()


def services(**settings):
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json=settings, timeout=10).raise_for_status()


def sent():
    """The requests the language model received, oldest first."""
    return requests.get(FAKE_LLM_URL + "/fake/requests", timeout=10).json()


def answers():
    """What LiteLLM answered to the relayed requests, oldest first."""
    return requests.get(FAKE_LLM_URL + "/fake/responses", timeout=10).json()


def observed():
    return requests.get(OBSERVED, timeout=10).json()


def enhance(**body):
    return requests.post(ENHANCE, json={"prompt": PROMPT, "mode": "video", **body}, timeout=REAL_MODEL_SECONDS)


def enhanced(response):
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["original"] == PROMPT
    assert answer["enhanced"].strip(), answer
    return answer["enhanced"]


def error(response, status, code):
    assert response.status_code == status, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, dict) and detail.get("code") == code, detail
    return detail


# --- the real model behind LiteLLM ---------------------------------------------------


def test_default_enhancement_of_the_real_model_returns_a_prompt():
    # upstream asked a model that thinks first for 512 tokens without thinking
    # room; the thinking used them up and the prompt came back empty
    started = time.monotonic()
    enhanced(enhance())
    seconds = time.monotonic() - started
    [request] = sent()
    assert request["model"] == "chat"
    assert request["max_tokens"] == DEFAULT_MAX_TOKENS
    # the model's own thinking: Maestro sends no reasoning setting
    assert "reasoning_effort" not in request
    # the load and the request run in one call: one load
    assert observed()["loads"] == ["chat"]
    [answer] = answers()
    print(f"\nqwen3:0.6b through LiteLLM, enhancement with the model's default thinking, Max tokens {DEFAULT_MAX_TOKENS}: "
          f"{answer['thinking_characters']} characters of thinking, {answer['song_characters']} characters of prompt, "
          f"finish_reason {answer['finish_reason']}, {seconds:.1f} s")
    assert answer["thinking_characters"] > 0, answer


def test_thinking_levels_reach_the_real_model():
    # LiteLLM reports no reasoning_tokens for Ollama, so the thinking is
    # measured in the characters of the reasoning LiteLLM returns; no thinking
    # at Off shows that LiteLLM forwards reasoning_effort to the model
    measured = {}
    for level in ("off", "low", "high"):
        requests.delete(FAKE_LLM_URL + "/fake/requests", timeout=10).raise_for_status()
        started = time.monotonic()
        enhanced(enhance(reasoning=level))
        seconds = time.monotonic() - started
        [request] = sent()
        assert request.get("reasoning_effort") == {"off": "none"}.get(level, level)
        assert request["max_tokens"] == DEFAULT_MAX_TOKENS
        [answer] = answers()
        measured[level] = {**answer, "seconds": round(seconds, 1)}
    columns = ("thinking_characters", "song_characters", "finish_reason", "seconds")
    print(f"\nqwen3:0.6b through LiteLLM, enhancement, Max tokens {DEFAULT_MAX_TOKENS}")
    print(" | ".join(("thinking level", "thinking characters", "prompt characters", "finish_reason", "seconds")))
    for level, figures in measured.items():
        print(" | ".join((level, *(str(figures[column]) for column in columns))))
    assert measured["off"]["thinking_characters"] == 0, measured
    for level in ("low", "high"):
        assert measured[level]["thinking_characters"] > 0, measured


def test_chosen_model_and_max_tokens_reach_the_model():
    enhanced(enhance(llm_model="chat-large", max_tokens=6000, reasoning="off"))
    [request] = sent()
    assert request["model"] == "chat-large"
    assert request["max_tokens"] == 6000
    assert request["reasoning_effort"] == "none"
    # the choice belongs to its request: the next one without a choice gets the configured model
    enhanced(enhance(reasoning="off"))
    assert sent()[-1]["model"] == "chat"


def test_options_list_the_models_of_the_provider():
    assert requests.get(OPTIONS, timeout=30).json() == {
        "provider": "remote",
        "models": ["chat", "chat-large", "ollama-chat"],
        "model": "chat",
        "reasoning": ["default", "off", "low", "medium", "high"],
        "default_reasoning": "default",
        "max_tokens": DEFAULT_MAX_TOKENS,
    }


def test_setting_sets_the_default_max_tokens():
    services(enhance_max_tokens=5000)
    assert requests.get(OPTIONS, timeout=30).json()["max_tokens"] == 5000
    enhanced(enhance(reasoning="off"))
    [request] = sent()
    assert (request["model"], request["max_tokens"]) == ("chat", 5000)


def test_enhancement_model_of_the_settings_is_a_local_model():
    # upstream runs the enhancement with enhance_llm_model_id on the local
    # provider, whatever llm_provider names: the settings offer that model only
    services(enhance_llm_model_id=LOCAL_ENHANCER)
    options = requests.get(OPTIONS, timeout=30).json()
    assert (options["provider"], options["model"], options["models"]) == ("local", LOCAL_ENHANCER, [LOCAL_ENHANCER])
    # a model of the remote provider is no choice of the local enhancement
    detail = error(enhance(llm_model="chat"), 400, "enhance.invalid_model")
    assert detail["params"] == {"value": "chat", "allowed": [LOCAL_ENHANCER]}
    assert observed()["loads"] == []
    assert sent() == []


def test_invalid_setting_names_the_setting():
    services(enhance_max_tokens="many")
    detail = error(enhance(), 500, "enhance.invalid_setting")
    assert detail["params"] == {"setting": "services.enhance_max_tokens", "value": "many"}
    assert observed()["loads"] == []


@pytest.mark.parametrize("body, code, params", [
    ({"llm_model": "gone-model"}, "enhance.invalid_model", {"value": "gone-model", "allowed": ["chat", "chat-large", "ollama-chat"]}),
    ({"reasoning": "extreme"}, "enhance.invalid_reasoning",
     {"value": "extreme", "allowed": ["default", "off", "low", "medium", "high"]}),
    ({"max_tokens": 0}, "enhance.invalid_max_tokens", {"value": 0, "minimum": 1}),
    ({"max_tokens": "many"}, "enhance.invalid_max_tokens", {"value": "many", "minimum": 1}),
])
def test_invalid_choice_is_refused_before_the_model_is_loaded(body, code, params):
    detail = error(enhance(**body), 400, code)
    assert detail["params"] == params
    assert observed()["loads"] == []
    assert sent() == []


def test_invalid_choice_messages():
    assert error(enhance(llm_model="gone-model"), 400, "enhance.invalid_model")["message"] == (
        "Choose one of the language models the prompt enhancement lists.")
    assert error(enhance(reasoning="extreme"), 400, "enhance.invalid_reasoning")["message"] == (
        "Choose one of the thinking levels the prompt enhancement lists.")
    assert error(enhance(max_tokens=0), 400, "enhance.invalid_max_tokens")["message"] == (
        "Max tokens must be a whole number of at least 1.")


def test_enhancement_stopped_at_the_limit_reports_the_limit():
    # Max tokens 16 holds thinking and prompt together: the model stops while it thinks
    detail = error(enhance(max_tokens=CUT_TOKENS), 422, "enhance.truncated")
    params = detail["params"]
    assert {"max_tokens": CUT_TOKENS, "finish_reason": "length", "model": "chat", "reasoning": "default"}.items() <= params.items(), params
    spent = f", {params['reasoning_tokens']} of them for thinking," if isinstance(params["reasoning_tokens"], int) else ""
    assert detail["message"] == f"The model stopped at its limit of {CUT_TOKENS} tokens{spent} {TRUNCATED_END}"
    [request] = sent()
    assert request["max_tokens"] == CUT_TOKENS


def test_model_slower_than_the_read_timeout_reports_the_timeout():
    requests.put(OBSERVED, json={"read_timeout": 1}, timeout=10).raise_for_status()
    detail = error(enhance(reasoning="off", max_tokens=512), 504, "enhance.timeout")
    assert detail["params"] == {"timeout_seconds": 1, "model": "chat", "reasoning": "off", "max_tokens": 512}
    assert detail["message"] == (
        "The language model did not answer within 1 s. Lower Max tokens or Thinking, or choose a faster model, "
        "then enhance the prompt again."
    )


def test_enhancement_loads_again_where_the_model_was_unloaded_before_its_request():
    # the harness unloads the model in the enhancement's thread right after its
    # load, as a job of the GPU can between the load and the request: the
    # enhancement loads it again and reaches the model
    requests.put(OBSERVED, json={"read_timeout": None, "unload_after_load": True}, timeout=10).raise_for_status()
    enhanced(enhance(reasoning="off"))
    assert observed()["loads"] == ["chat", "chat"], observed()["loads"]


def test_running_generation_answers_409_with_upstreams_sentence():
    requests.put(GENERATION, json={"running": True}, timeout=10).raise_for_status()
    response = enhance()
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == GENERATION_RUNNING
    assert sent() == []


def test_model_changed_three_times_reports_model_changed():
    # the harness unloads the model right after each of three loads, as other
    # requests can between the enhancement's load and its request
    requests.put(OBSERVED, json={"read_timeout": None, "unload_after_load": 3}, timeout=10).raise_for_status()
    detail = error(enhance(reasoning="off"), 503, "enhance.model_changed")
    assert detail["params"] == {"attempts": 3, "model": "chat", "reasoning": "off"}
    assert detail["message"] == (
        "Other requests changed the language model 3 times before this enhancement could start. Enhance the prompt again.")
    assert observed()["loads"] == ["chat", "chat", "chat"]
    assert sent() == []


def test_unreachable_provider_names_its_address():
    services(llm_remote_url="http://litellm:1")
    detail = error(enhance(), 502, "enhance.unreachable")
    assert detail["params"]["url"] == "http://litellm:1", detail
    assert detail["message"] == (
        "Maestro cannot reach the language model at http://litellm:1. Check the address of the provider in Settings, "
        "then enhance the prompt again."
    )


def test_provider_refusal_reports_the_providers_message():
    # LiteLLM's ollama_chat provider without drop_params refuses the
    # presence_penalty of upstream's enhancement with HTTP 400
    services(llm_model_id="ollama-chat")
    detail = error(enhance(), 502, "enhance.provider_error")
    assert detail["params"]["status"] == 400, detail
    assert "presence_penalty" in detail["params"]["provider_message"], detail
    assert detail["message"] == (
        f"The language model provider refused the request with HTTP 400: {detail['params']['provider_message']}")
    assert {"model": "ollama-chat", "reasoning": "default", "max_tokens": DEFAULT_MAX_TOKENS}.items() <= detail["params"].items()


def test_queued_enhancement_returns_a_prompt_with_the_defaults():
    # upstream enhances a queued job once its turn on the GPU comes, in the
    # queue's thread; the job carries no choice of the browser, so the defaults
    # of the settings apply. The harness unloads the model once after its load,
    # and the enhancement loads it again (regression B13 for the queued path)
    requests.put(OBSERVED, json={"read_timeout": None, "unload_after_load": 1}, timeout=10).raise_for_status()
    answer = requests.post(DEFERRED, json={"prompt": PROMPT, "mode": "video"}, timeout=REAL_MODEL_SECONDS).json()
    assert "error" not in answer, answer
    assert answer["prompt"].strip() and answer["prompt"] != PROMPT, answer
    [request] = sent()
    assert request["max_tokens"] == DEFAULT_MAX_TOKENS
    assert "reasoning_effort" not in request
    assert observed()["loads"] == ["chat", "chat"], observed()["loads"]


def test_queued_enhancement_stopped_at_the_limit_ends_the_job_with_the_code():
    # Max tokens 16 in the queued payload: the job ends with the coded error and
    # keeps the prompt it was queued with
    answer = requests.post(DEFERRED, json={"prompt": PROMPT, "mode": "video", "max_tokens": CUT_TOKENS},
                           timeout=REAL_MODEL_SECONDS).json()
    assert answer.get("status") == 422 and answer["detail"]["code"] == "enhance.truncated", answer
    assert answer["prompt"] == PROMPT, answer


# --- the answer a small model does not give on demand: the fake model -------------------


def test_speech_writer_keeps_its_limit_without_max_tokens():
    # The speech writer asks for 2048 tokens and 16384 of thinking. The subject
    # is the limit of the request: the real model on the CPU needs minutes to
    # use 18432 tokens, so the fake model answers at once, with an empty script.
    services(llm_remote_url=EMPTY_MODEL_URL)
    speech = {"mode": "audio", "tts_enhance_mode": "monologue"}
    assert error(enhance(**speech), 502, "enhance.empty")["message"] == EMPTY_MESSAGE
    assert sent()[0]["max_tokens"] == SPEECH_TOKENS
    # a Max tokens of the user limits the speech writer as well
    requests.delete(FAKE_LLM_URL + "/fake/requests", timeout=10).raise_for_status()
    assert error(enhance(**speech, max_tokens=6000), 502, "enhance.empty")["message"] == EMPTY_MESSAGE
    assert sent()[0]["max_tokens"] == 6000


def test_empty_answer_reports_an_empty_prompt():
    services(llm_remote_url=EMPTY_MODEL_URL)
    detail = error(enhance(), 502, "enhance.empty")
    assert detail["message"] == EMPTY_MESSAGE
    assert detail["params"] == {"finish_reason": "stop", "model": "chat", "reasoning": "default"}


# --- the interface -------------------------------------------------------------------------


def open_prompt(page: Page):
    """Load the interface below the prefix; return the prompt field once the enhancement settings loaded."""
    # the first-run welcome dialog covers the interface until it was seen once
    page.add_init_script("localStorage.setItem('maestro_welcome_seen_v1', '1')")
    page.goto(APP)
    page.wait_for_function("document.getElementById('root') && document.getElementById('root').children.length > 0", timeout=15000)
    prompt = page.locator("textarea.studio-prompt-textarea").first
    expect(prompt).to_be_visible(timeout=15000)
    return prompt


def open_settings(page: Page):
    page.get_by_text("Prompt enhancement settings").click()
    settings = page.get_by_role("group", name="Prompt enhancement")
    expect(settings.get_by_label("Language model")).to_be_enabled()
    return settings


def click_enhance(page: Page, prompt, text=PROMPT):
    """Fill the prompt and click «Enhance prompt»; fail within REQUEST_SECONDS where no request leaves.

    The interface refuses some enhancements before it sends a request, such as
    while the selected model loads, with a sentence of its own; only the model's
    answer gets the long wait of the test.
    """
    prompt.fill(text)
    with page.expect_request(lambda request: request.method == "POST" and request.url.endswith(ENHANCE_PATH),
                             timeout=REQUEST_SECONDS * 1000):
        page.get_by_role("button", name="Enhance prompt", exact=True).click()


def test_settings_offer_and_keep_the_choice(page: Page):
    open_prompt(page)
    settings = open_settings(page)
    assert settings.locator("select, input, button").evaluate_all("nodes => nodes.map(node => node.getAttribute('aria-label'))") == [
        "Language model", "Thinking", "Max tokens",
    ]
    model, thinking, max_tokens = (settings.get_by_label(name) for name in ("Language model", "Thinking", "Max tokens"))
    expect(model.locator("option")).to_have_text(["chat", "chat-large", "ollama-chat"])
    expect(model).to_have_value("chat")
    expect(thinking.locator("option")).to_have_text(["Model's default", "Off", "Low", "Medium", "High"])
    expect(thinking).to_have_value("default")
    expect(max_tokens).to_have_value("")
    expect(max_tokens).to_have_attribute("placeholder", str(DEFAULT_MAX_TOKENS))
    expect(settings).to_contain_text(
        "Max tokens limits thinking and the prompt together, and the model divides them. More thinking needs a higher "
        "limit and more time."
    )
    model.select_option("chat-large")
    thinking.select_option(label="Low")
    max_tokens.fill("7000")
    page.reload()
    open_prompt(page)
    settings = open_settings(page)
    expect(settings.get_by_label("Language model")).to_have_value("chat-large")
    expect(settings.get_by_label("Thinking")).to_have_value("low")
    expect(settings.get_by_label("Max tokens")).to_have_value("7000")
    # the song writer keeps its own choice
    assert page.evaluate("localStorage.getItem('maestro_song_writer')") is None


def test_enhance_fills_the_prompt_with_the_choice(page: Page):
    prompt = open_prompt(page)
    open_settings(page).get_by_label("Thinking").select_option(label="Off")
    click_enhance(page, prompt)
    alert = page.get_by_role("alert").filter(has_text="Prompt enhancement failed")
    page.wait_for_function(
        "([field, original]) => (field.value.trim() !== '' && field.value !== original)"
        " || [...document.querySelectorAll('[role=alert]')].some(node => node.textContent.includes('Prompt enhancement failed'))",
        arg=[prompt.element_handle(), PROMPT],
        timeout=REAL_MODEL_SECONDS * 1000,
    )
    assert alert.count() == 0, alert.all_inner_texts()
    expect(prompt).to_have_value(re.compile(r"\S"))
    [request] = sent()
    assert request["reasoning_effort"] == "none"
    assert request["max_tokens"] == DEFAULT_MAX_TOKENS


def test_enhancement_stopped_at_the_limit_keeps_the_prompt_and_shows_the_sentence(page: Page):
    # Max tokens 16 entered in the settings goes with the request, and the real
    # model stops while it thinks
    prompt = open_prompt(page)
    open_settings(page).get_by_label("Max tokens").fill(str(CUT_TOKENS))
    click_enhance(page, prompt)
    expect(page.get_by_role("alert").filter(has_text="Prompt enhancement failed")).to_have_text(
        re.compile(rf"^Prompt enhancement failed: The model stopped at its limit of {CUT_TOKENS} tokens"
                   rf"(, \d+ of them for thinking,)? {re.escape(TRUNCATED_END)}$"),
        timeout=REAL_MODEL_SECONDS * 1000)
    expect(prompt).to_have_value(PROMPT)
    [request] = sent()
    assert request["max_tokens"] == CUT_TOKENS


def test_empty_answer_of_the_model_keeps_the_prompt(page: Page):
    services(llm_remote_url=EMPTY_MODEL_URL)
    prompt = open_prompt(page)
    click_enhance(page, prompt)
    expect(page.get_by_role("alert").filter(has_text="Prompt enhancement failed")).to_have_text(
        f"Prompt enhancement failed: {EMPTY_MESSAGE}", timeout=60000)
    expect(prompt).to_have_value(PROMPT)


def test_running_generation_shows_upstreams_sentence(page: Page):
    prompt = open_prompt(page)
    requests.put(GENERATION, json={"running": True}, timeout=10).raise_for_status()
    click_enhance(page, prompt)
    expect(page.get_by_role("alert").filter(has_text="Prompt enhancement failed")).to_have_text(
        f"Prompt enhancement failed: {GENERATION_RUNNING}")
    expect(prompt).to_have_value(PROMPT)
