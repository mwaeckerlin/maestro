"""Write Song (Audio › Music) and the Director's music track with the song writer of the image.

The harness runs both song writers of the image's launch.py with the real
services.llm_service. Its remote provider is LiteLLM with qwen3:0.6b on Ollama,
reached through the relay of fake-llm, which keeps every request Maestro sends.
These tests measure the real model: what each thinking level costs, the chosen
model, the token limit, a song stopped at 16 tokens, a read timeout shorter
than the song, the server's answers while the model writes, LiteLLM's refusal
and its model list.

A small model does not leave out [STYLE] and [LYRICS] on demand. Only for that
case a test points the provider at the fake model of fake-llm
(use_fake_model), whose answer has neither section.
"""
import json
import os
import re
import threading
import time

import pytest
import requests
from playwright.sync_api import Page, expect

from conftest import HARNESS_URL, PREFIX, PROXY_URL

FAKE_LLM_URL = os.environ.get("FAKE_LLM_URL", "http://fake-llm:8000")
# LiteLLM of the stack itself, without the relay that keeps Maestro's requests
LITELLM_URL = os.environ.get("LITELLM_URL", "http://litellm:4000")
LITELLM_KEY = os.environ.get("LITELLM_KEY", "")
# the fake model itself, for an answer without sections
FAKE_MODEL_URL = "http://fake-llm:8000"
# the relay to LiteLLM whose model list answers after 5 s
SLOW_MODELS_URL = "http://fake-llm:8000/slow-models"
# the answer length and Max tokens at which the real model stops before the song
CUT_TOKENS = 16
# the end of the sentence of a song stopped at its limit
TRUNCATED_END = "before the song was complete. Raise Max tokens or lower Thinking, then write the song again."
APP = PROXY_URL + PREFIX + "/"
WRITE = HARNESS_URL + "/api/v1/llm/write-song"
OPTIONS = HARNESS_URL + "/api/v1/llm/write-song/options"
DIRECTOR = HARNESS_URL + "/api/v1/director/generate-music"
OBSERVED = HARNESS_URL + "/api/v1/e2e/observed"
DESCRIPTION = "a fast death metal song about the death of god"
# the same seed for every song of the real model
SEED = 7
# qwen3:0.6b on the CPU: a song with high thinking takes minutes
REAL_MODEL_SECONDS = 900
# the default of the setting song_writer_max_tokens
DEFAULT_MAX_TOKENS = 12288
# the answer tokens upstream asks for a song (MiniMax Music3 excepted)
ANSWER_TOKENS = 1024
AUDIO_WORKFLOWS = (
    "Generate speech and cloned voices", "Create songs and instrumental music", "Generate synchronized sound effects",
    "Combine and balance audio tracks", "Replace voices in an existing video",
)
MUSIC = "Create songs and instrumental music"
STYLE_FIELD = re.compile("^Describe it like you're briefing musicians")
LYRICS_FIELD = re.compile(r"^\[Verse\]\nYour lyrics here")
DESCRIPTION_FIELD = re.compile("^e.g. an upbeat synthwave track")


@pytest.fixture(autouse=True)
def fresh_services():
    """Maestro's services settings of the harness and empty records for every test."""
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json={}, timeout=10).raise_for_status()
    requests.put(OBSERVED, json={"read_timeout": None}, timeout=10).raise_for_status()
    requests.delete(FAKE_LLM_URL + "/fake/requests", timeout=10).raise_for_status()
    yield
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json={}, timeout=10).raise_for_status()
    requests.put(OBSERVED, json={"read_timeout": None}, timeout=10).raise_for_status()


def services(**settings):
    requests.put(HARNESS_URL + "/api/v1/e2e/services", json=settings, timeout=10).raise_for_status()


def use_fake_model(**settings):
    services(llm_remote_url=FAKE_MODEL_URL, **settings)


def sent():
    """The requests the language model received, oldest first."""
    return requests.get(FAKE_LLM_URL + "/fake/requests", timeout=10).json()


def observed():
    """The model loads, the Director's tracks and the figures of the last request."""
    return requests.get(OBSERVED, timeout=10).json()


def write(url=WRITE, **body):
    return requests.post(url, json={"description": DESCRIPTION, "seed": SEED, **body}, timeout=REAL_MODEL_SECONDS)


def error(response, status, code):
    assert response.status_code == status, response.text
    detail = response.json()["detail"]
    assert detail["code"] == code, detail
    return detail


def song(response):
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["style"].strip() and answer["lyrics"].strip(), answer
    return answer


# --- the real model behind LiteLLM ---------------------------------------------------


def test_default_song_from_the_real_model():
    song(write())
    [request] = sent()
    assert request["model"] == "chat"
    assert request["max_tokens"] == DEFAULT_MAX_TOKENS
    # the model's own thinking: Maestro sends no reasoning setting
    assert "reasoning_effort" not in request
    # the song writer loads the model once per song
    assert observed()["loads"] == ["chat"]


def test_request_without_a_seed_samples_with_the_seed_of_the_stack():
    # the interface sends no seed; LiteLLM of the stack gives such a request
    # SEED (tests/e2e/litellm/config.yaml), so the song of the interface
    # samples the same way on every run, and a seed of the request still counts
    def answer(**seed):
        response = requests.post(
            LITELLM_URL + "/v1/chat/completions", headers={"Authorization": f"Bearer {LITELLM_KEY}"}, timeout=REAL_MODEL_SECONDS,
            json={"model": "chat", "messages": [{"role": "user", "content": "Write a short poem about the sea."}],
                  "temperature": 1.5, "max_tokens": 32, "reasoning_effort": "none", **seed},
        )
        assert response.status_code == 200, response.text
        return response.json()["choices"][0]["message"]["content"]

    # Ollama samples the first request of a prompt, before the prompt is in its
    # cache, differently from the later ones, even with the same seed; a first
    # request puts the prompt in the cache, so the compared requests start alike
    answer()
    without_seed, with_seed, other_seed = answer(), answer(seed=SEED), answer(seed=SEED + 1)
    assert without_seed == with_seed, (without_seed, with_seed)
    assert other_seed != with_seed, (other_seed, with_seed)


def test_thinking_levels_on_the_real_model():
    # LiteLLM reports no reasoning_tokens for Ollama, so the thinking is
    # measured in the characters of the reasoning LiteLLM returns
    measured = {}
    for level in ("default", "off", "low", "medium", "high"):
        requests.delete(FAKE_LLM_URL + "/fake/requests", timeout=10).raise_for_status()
        started = time.monotonic()
        song(write(reasoning=level))
        seconds = time.monotonic() - started
        [request] = sent()
        assert request.get("reasoning_effort") == {"default": None, "off": "none"}.get(level, level)
        assert request["max_tokens"] == DEFAULT_MAX_TOKENS
        [answer] = requests.get(FAKE_LLM_URL + "/fake/responses", timeout=10).json()
        measured[level] = {**answer, "seconds": round(seconds, 1)}
    columns = ("completion_tokens", "reasoning_tokens", "thinking_characters", "song_characters", "finish_reason", "seconds")
    print("\nqwen3:0.6b through LiteLLM, Max tokens 12288")
    print(" | ".join(("thinking level", *columns)))
    for level, figures in measured.items():
        print(" | ".join((level, *(str(figures[column]) for column in columns))))
    assert measured["off"]["thinking_characters"] == 0, measured
    for level in ("default", "low", "medium", "high"):
        assert measured[level]["thinking_characters"] > 0, measured


def test_chosen_model_and_max_tokens_reach_the_model():
    song(write(llm_model="chat-large", max_tokens=6000, reasoning="off"))
    [request] = sent()
    assert request["model"] == "chat-large"
    assert request["max_tokens"] == 6000
    assert observed()["metrics"]["model_id"] == "chat-large"
    # the choice belongs to its request: the next one without a choice gets the configured model
    song(write(reasoning="off"))
    assert sent()[-1]["model"] == "chat"


def test_options_list_the_models_of_the_provider():
    options = requests.get(OPTIONS, timeout=30).json()
    assert options == {
        "provider": "remote",
        "models": ["chat", "chat-large", "ollama-chat"],
        "model": "chat",
        "reasoning": ["default", "off", "low", "medium", "high"],
        "default_reasoning": "default",
        "max_tokens": DEFAULT_MAX_TOKENS,
    }


def test_setting_sets_the_default_max_tokens():
    services(song_writer_max_tokens=5000)
    assert requests.get(OPTIONS, timeout=30).json()["max_tokens"] == 5000
    song(write(reasoning="off"))
    assert sent()[0]["max_tokens"] == 5000


def test_setting_null_means_the_default():
    services(song_writer_max_tokens=None)
    assert requests.get(OPTIONS, timeout=30).json()["max_tokens"] == DEFAULT_MAX_TOKENS
    song(write(reasoning="off"))
    assert sent()[0]["max_tokens"] == DEFAULT_MAX_TOKENS


def test_invalid_setting_names_the_setting():
    services(song_writer_max_tokens="many")
    detail = error(write(), 500, "song_writer.invalid_setting")
    assert detail["params"] == {"setting": "services.song_writer_max_tokens", "value": "many"}
    assert detail["message"] == (
        "The administrator's default for Max tokens (services.song_writer_max_tokens) is not a whole number of at "
        "least 1. Enter Max tokens yourself, or ask the administrator to correct it."
    )
    assert sent() == []
    # a choice of the user does not need the setting
    song(write(max_tokens=4000, reasoning="off"))


def test_provider_refusal_reports_the_providers_message():
    # LiteLLM knows no model of this name and refuses with HTTP 400
    services(llm_model_id="missing-model")
    detail = error(write(), 502, "song_writer.provider_error")
    assert detail["params"]["status"] == 400, detail
    assert "missing-model" in detail["params"]["provider_message"], detail
    assert detail["message"] == f"The language model provider refused the request with HTTP 400: {detail['params']['provider_message']}"
    assert {"model": "missing-model", "reasoning": "default", "max_tokens": DEFAULT_MAX_TOKENS}.items() <= detail["params"].items()


def test_unreachable_provider_names_its_address():
    services(llm_remote_url="http://litellm:1")
    detail = error(write(), 502, "song_writer.unreachable")
    assert detail["params"]["url"] == "http://litellm:1", detail
    assert detail["message"] == (
        "Maestro cannot reach the language model at http://litellm:1. Check the address of the provider in Settings, "
        "then write the song again."
    )


# --- requests the song writer refuses before it loads the model -----------------------


@pytest.mark.parametrize("body, code, params", [
    ({"max_tokens": 0}, "song_writer.invalid_max_tokens", {"value": 0, "minimum": ANSWER_TOKENS}),
    ({"max_tokens": "many"}, "song_writer.invalid_max_tokens", {"value": "many", "minimum": ANSWER_TOKENS}),
    ({"max_tokens": 4000.5}, "song_writer.invalid_max_tokens", {"value": 4000.5, "minimum": ANSWER_TOKENS}),
    # below the answer upstream asks for, so nothing is left for the song
    ({"max_tokens": 500}, "song_writer.invalid_max_tokens", {"value": 500, "minimum": ANSWER_TOKENS}),
    # a longer song raises the minimum
    ({"max_new_tokens": 2000, "max_tokens": 1500}, "song_writer.invalid_max_tokens", {"value": 1500, "minimum": 2000}),
    ({"max_new_tokens": "abc"}, "song_writer.invalid_answer_tokens", {"value": "abc", "minimum": 1}),
    ({"max_new_tokens": None}, "song_writer.invalid_answer_tokens", {"value": "None", "minimum": 1}),
    ({"reasoning": "extreme"}, "song_writer.invalid_reasoning", {"value": "extreme"}),
    # a model LiteLLM does not list for Maestro's key
    ({"llm_model": "o1-pro"}, "song_writer.invalid_model", {"value": "o1-pro", "allowed": ["chat", "chat-large", "ollama-chat"]}),
])
def test_invalid_choice_is_refused_before_the_model_is_loaded(body, code, params):
    detail = error(write(**body), 400, code)
    assert params.items() <= detail["params"].items(), detail
    assert sent() == []
    assert observed()["loads"] == []


def test_invalid_choice_messages():
    assert error(write(max_tokens=500), 400, "song_writer.invalid_max_tokens")["message"] == (
        "Max tokens must be a whole number of at least 1024, the length of the song this music model asks for."
    )
    assert error(write(max_new_tokens="abc"), 400, "song_writer.invalid_answer_tokens")["message"] == (
        "max_new_tokens, the length of the song, must be a whole number of at least 1."
    )
    assert error(write(reasoning="extreme"), 400, "song_writer.invalid_reasoning")["message"] == (
        "Choose one of the thinking levels the song writer lists."
    )
    assert error(write(llm_model="o1-pro"), 400, "song_writer.invalid_model")["message"] == (
        "Choose one of the language models the song writer lists."
    )


def test_unreadable_model_list_names_its_address():
    # the configured model needs no list of the provider, another model does;
    # upstream's get_available_models answers an unreadable list with an empty one
    services(llm_remote_url="http://litellm:1")
    detail = error(write(llm_model="chat-large"), 502, "song_writer.models_unreadable")
    assert detail["params"] == {"provider": "remote", "url": "http://litellm:1/v1/models", "value": "chat-large",
                                "allowed": ["chat"]}, detail
    assert detail["message"] == (
        "Maestro cannot read the list of models of the provider at http://litellm:1/v1/models, so it cannot check "
        "chat-large. Check the address and key of the provider in Settings, or choose the configured model, then "
        "write the song again."
    )
    assert observed()["loads"] == []


def test_remote_provider_without_a_model_says_so():
    services(llm_model_id="")
    detail = error(write(), 400, "song_writer.no_model")
    assert detail["params"] == {"provider": "remote"}, detail
    assert detail["message"] == "Choose a model for the selected LLM provider in Settings."
    assert sent() == []
    assert observed()["loads"] == []


@pytest.mark.parametrize("raw, code, value", [
    ('"max_tokens": NaN', "song_writer.invalid_max_tokens", "nan"),
    ('"max_new_tokens": Infinity', "song_writer.invalid_answer_tokens", "inf"),
])
def test_non_finite_number_is_refused_with_its_code(raw, code, value):
    # Python's JSON reader accepts NaN and Infinity, the JSON answer cannot carry them
    body = '{"description": %s, %s}' % (json.dumps(DESCRIPTION), raw)
    response = requests.post(WRITE, data=body, headers={"Content-Type": "application/json"}, timeout=30)
    assert error(response, 400, code)["params"]["value"] == value
    assert observed()["loads"] == []


# --- what the real model does at its limits ---------------------------------------------


def truncated_message(params):
    # LiteLLM reports no thinking tokens for Ollama, so the sentence names them only where they were counted
    spent = f", {params['reasoning_tokens']} of them for thinking," if isinstance(params["reasoning_tokens"], int) else ""
    return f"The model stopped at its limit of {params['max_tokens']} tokens{spent} {TRUNCATED_END}"


def test_song_stopped_at_the_limit_reports_the_limit():
    # a song of 16 tokens with Max tokens 16: the model stops while it thinks
    detail = error(write(max_new_tokens=CUT_TOKENS, max_tokens=CUT_TOKENS), 422, "song_writer.truncated")
    params = detail["params"]
    assert {"max_tokens": CUT_TOKENS, "finish_reason": "length", "model": "chat", "reasoning": "default"}.items() <= params.items(), params
    assert set(params) == {"max_tokens", "reasoning_tokens", "answer_tokens", "finish_reason", "model", "reasoning"}, params
    assert detail["message"] == truncated_message(params)
    [request] = sent()
    assert request["max_tokens"] == CUT_TOKENS


def test_model_slower_than_the_read_timeout_reports_the_timeout():
    # the real model takes several seconds for a song, the read timeout is 1 s
    # instead of 600 s; without thinking and with the song's own length the
    # request the model goes on with after the timeout stays short
    requests.put(OBSERVED, json={"read_timeout": 1}, timeout=10).raise_for_status()
    detail = error(write(reasoning="off", max_tokens=ANSWER_TOKENS), 504, "song_writer.timeout")
    assert detail["params"] == {"timeout_seconds": 1, "model": "chat", "reasoning": "off", "max_tokens": ANSWER_TOKENS}
    assert detail["message"] == (
        "The language model did not answer within 1 s. Lower Max tokens or Thinking, or choose a faster model, "
        "then write the song again."
    )


def answer_of(thread, result, seconds, what):
    thread.join(seconds)
    assert not thread.is_alive(), f"{what} did not answer within {seconds} s"
    assert "response" in result, f"{what} ended without an answer: {result.get('error')!r}"
    return result["response"]


def in_background(call):
    """A started thread that runs `call` and keeps its answer, or its exception, in the returned dict."""
    result = {}

    def run():
        try:
            result["response"] = call()
        except Exception as failure:  # the test reports it with answer_of
            result["error"] = failure

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def test_server_and_other_model_calls_answer_while_the_model_writes():
    # on the event loop, or in one shared worker, the ping and the second
    # model call waited for the song of the real model
    writer, written = in_background(write)
    deadline = time.monotonic() + 30
    while not sent():
        assert time.monotonic() < deadline, "the song request did not reach the model"
        assert writer.is_alive(), f"the song ended before it reached the model: {written}"
        time.sleep(0.05)
    started = time.monotonic()
    ping = requests.get(HARNESS_URL + "/api/v1/e2e/ping", timeout=30)
    pinged = time.monotonic() - started
    generator, generated = in_background(lambda: requests.post(
        HARNESS_URL + "/api/v1/llm/generate", json={"prompt": "a title", "max_new_tokens": 64}, timeout=REAL_MODEL_SECONDS))
    # the second model call reaches the model while the song is still written
    while len(sent()) < 2:
        assert generator.is_alive() or "response" in generated, f"the second model call failed: {generated.get('error')!r}"
        assert "response" not in generated, f"the second model call answered without the model: {generated['response'].text}"
        assert writer.is_alive(), "the song ended before the second model call reached the model"
        assert time.monotonic() < deadline + 30, "the second model call did not reach the model"
        time.sleep(0.05)
    assert ping.status_code == 200
    assert pinged < 2, f"the server answered after {pinged:.1f}s, while the model wrote"
    song_response = answer_of(writer, written, REAL_MODEL_SECONDS, "the song")
    assert song_response.status_code == 200, song_response.text
    generated_response = answer_of(generator, generated, REAL_MODEL_SECONDS, "the second model call")
    assert generated_response.status_code == 200, generated_response.text


def test_server_answers_while_the_choice_reads_a_slow_model_list():
    # another model than the configured one makes the song writer read the
    # provider's model list, which answers after 5 s here; on the event loop
    # the ping waited those 5 s
    services(llm_remote_url=SLOW_MODELS_URL)
    writer, written = in_background(lambda: write(llm_model="chat-large", reasoning="off"))
    deadline = time.monotonic() + 30
    while not requests.get(FAKE_LLM_URL + "/fake/listings", timeout=10).json():
        assert time.monotonic() < deadline, "the song writer did not ask for the model list"
        assert writer.is_alive(), f"the song ended before it asked for the model list: {written}"
        time.sleep(0.05)
    started = time.monotonic()
    ping = requests.get(HARNESS_URL + "/api/v1/e2e/ping", timeout=30)
    pinged = time.monotonic() - started
    assert ping.status_code == 200
    assert pinged < 2, f"the server answered after {pinged:.1f}s, while the song writer read the model list"
    song(answer_of(writer, written, REAL_MODEL_SECONDS, "the song"))
    assert sent()[-1]["model"] == "chat-large"


def test_unload_for_a_job_of_the_gpu_leaves_a_remote_song_its_model():
    # upstream unloads the language model before every job of the GPU; a
    # remote model holds no memory of the GPU, so the unload answers at once
    # and the running song keeps its model
    writer, written = in_background(write)
    deadline = time.monotonic() + 30
    while not sent():
        assert time.monotonic() < deadline, "the song request did not reach the model"
        assert writer.is_alive(), f"the song ended before it reached the model: {written}"
        time.sleep(0.05)
    started = time.monotonic()
    unload = requests.post(HARNESS_URL + "/api/v1/e2e/gpu-job-unload", timeout=30)
    took = time.monotonic() - started
    assert unload.status_code == 200, unload.text
    assert took < 2, f"the unload answered after {took:.1f}s, while the song was written"
    assert writer.is_alive(), "the song ended before the unload; the test measured nothing"
    assert unload.json()["loaded"] is True, "the unload took the model from the running song"
    song(answer_of(writer, written, REAL_MODEL_SECONDS, "the song"))


def test_song_loads_again_where_the_model_was_unloaded_before_its_request():
    # the harness unloads the model in the song's thread right after its load,
    # so the song finds it unloaded at its request, as after a job of the GPU
    # between the load and the request: the song loads it again and is written
    requests.put(OBSERVED, json={"read_timeout": None, "unload_after_load": True}, timeout=10).raise_for_status()
    song(write(reasoning="off"))
    assert observed()["loads"] == ["chat", "chat"], observed()["loads"]


# --- the answer a small model does not give on demand: the fake model -------------------


def test_answer_without_sections_names_the_missing_sections():
    use_fake_model()
    detail = error(write(), 502, "song_writer.no_sections")
    assert detail["params"]["missing"] == ["STYLE", "LYRICS"]
    assert detail["params"]["finish_reason"] == "stop"
    assert detail["message"] == (
        "The model answered without the [STYLE] and [LYRICS] the song needs. Write the song again, or choose another model."
    )
    # an instrumental song needs no lyrics
    detail = error(write(instrumental=True), 502, "song_writer.no_sections")
    assert detail["params"]["missing"] == ["STYLE"]


# --- the Director's music track -------------------------------------------------------


def test_director_writes_the_song_with_the_choice_and_renders_it():
    answer = write(DIRECTOR, llm_model="chat-large", reasoning="off", max_tokens=6000)
    assert answer.status_code == 200, answer.text
    track = answer.json()
    assert track["style"].strip() and track["lyrics"].strip(), track
    assert track["filename"] == "track.wav"
    [request] = sent()
    assert (request["model"], request["reasoning_effort"], request["max_tokens"]) == ("chat-large", "none", 6000)
    [rendered] = observed()["tracks"]
    assert (rendered["params"]["prompt"], rendered["params"]["alt_prompt"]) == (track["lyrics"], track["style"])


def test_director_reports_the_coded_error_and_renders_nothing():
    detail = error(write(DIRECTOR, max_new_tokens=CUT_TOKENS, max_tokens=CUT_TOKENS), 422, "song_writer.truncated")
    assert detail["params"]["max_tokens"] == CUT_TOKENS
    assert detail["params"]["finish_reason"] == "length"
    assert observed()["tracks"] == []


def test_director_refuses_an_invalid_choice_before_the_model_is_loaded():
    error(write(DIRECTOR, max_new_tokens=None), 400, "song_writer.invalid_answer_tokens")
    error(write(DIRECTOR, llm_model="o1-pro"), 400, "song_writer.invalid_model")
    assert sent() == []
    assert observed()["loads"] == []
    assert observed()["tracks"] == []


# --- the Write Song panel ----------------------------------------------------------


def open_write_song(page: Page, *, loaded=True):
    """Load the interface below the prefix and open Audio › Music; return the song writer settings."""
    # the first-run welcome dialog covers the interface until it was seen once
    page.add_init_script("localStorage.setItem('maestro_welcome_seen_v1', '1')")
    page.goto(APP)
    page.wait_for_function("document.getElementById('root') && document.getElementById('root').children.length > 0", timeout=15000)
    # the media switch of the studio; the gallery has an Audio filter of the same name
    audio = page.get_by_test_id("studio-workflow-header").get_by_role("button", name="Audio", exact=True)
    expect(audio).to_be_enabled(timeout=15000)
    audio.click()
    workflow = page.locator(", ".join(f'button[aria-expanded][title="{title}"]' for title in AUDIO_WORKFLOWS))
    expect(workflow).to_be_visible()
    if workflow.get_attribute("title") != MUSIC:
        workflow.click()
        page.get_by_role("dialog", name="Choose a workflow").get_by_role("button", name=re.compile(r"^Music")).click()
    writer = page.get_by_role("group", name="Song writer")
    expect(writer).to_be_visible()
    if loaded:
        # the settings are usable once the server's options arrived
        expect(writer.get_by_label("Language model")).to_be_enabled()
    return writer


def click_write_song(page: Page):
    page.get_by_placeholder(DESCRIPTION_FIELD).fill(DESCRIPTION)
    page.get_by_role("button", name="Write Song").click()


def expect_alert(page: Page, text, detail=None):
    expect(page.get_by_role("alert").filter(has_text=text[:20])).to_have_text(text)
    details = page.locator("details", has_text="Technical details")
    if detail is None:
        expect(details).to_have_count(0)
    else:
        details.locator("summary").click()
        expect(details.locator("pre")).to_contain_text(detail)
    expect(page.get_by_placeholder(STYLE_FIELD)).to_have_value("")


def test_panel_offers_and_keeps_the_choice(page: Page):
    writer = open_write_song(page)
    # the controls of the panel, in their order
    assert writer.locator("select, input, button").evaluate_all("nodes => nodes.map(node => node.getAttribute('aria-label'))") == [
        "Language model", "Thinking", "Max tokens",
    ]
    model, thinking, max_tokens = (writer.get_by_label(name) for name in ("Language model", "Thinking", "Max tokens"))
    expect(model.locator("option")).to_have_text(["chat", "chat-large", "ollama-chat"])
    expect(model).to_have_value("chat")
    expect(thinking.locator("option")).to_have_text(["Model's default", "Off", "Low", "Medium", "High"])
    expect(thinking).to_have_value("default")
    # empty, with the server's default as placeholder, so the field can be cleared
    expect(max_tokens).to_have_value("")
    expect(max_tokens).to_have_attribute("placeholder", str(DEFAULT_MAX_TOKENS))
    expect(writer).to_contain_text(
        "Max tokens limits thinking and the song together, and the model divides them. A song needs about 1024 tokens, "
        "so more thinking needs a higher limit and more time."
    )

    model.select_option("chat-large")
    thinking.select_option(label="High")
    max_tokens.fill("9000")
    page.reload()

    writer = open_write_song(page)
    expect(writer.get_by_label("Language model")).to_have_value("chat-large")
    expect(writer.get_by_label("Thinking")).to_have_value("high")
    expect(writer.get_by_label("Max tokens")).to_have_value("9000")


def test_write_song_fills_style_and_lyrics_with_the_choice(page: Page):
    writer = open_write_song(page)
    writer.get_by_label("Thinking").select_option(label="Off")
    click_write_song(page)
    style = page.get_by_placeholder(STYLE_FIELD)
    # the cause Write Song shows beside its button ends the wait and names itself
    panel = page.get_by_role("button", name="Write Song").locator("xpath=..")
    page.wait_for_function(
        "([style, panel]) => style.value.trim() !== '' || panel.querySelector('[role=alert]') !== null",
        arg=[style.element_handle(), panel.element_handle()],
        timeout=REAL_MODEL_SECONDS * 1000,
    )
    assert panel.get_by_role("alert").count() == 0, panel.get_by_role("alert").all_inner_texts()
    expect(style).to_have_value(re.compile(r"\S"))
    expect(page.get_by_placeholder(LYRICS_FIELD)).to_have_value(re.compile(r"\S"))
    [request] = sent()
    assert request["reasoning_effort"] == "none"
    assert request["max_tokens"] == DEFAULT_MAX_TOKENS


def test_retired_stored_choice_gives_way_visibly(page: Page):
    page.add_init_script("localStorage.setItem('maestro_song_writer', JSON.stringify({llm_model: 'gone-model', reasoning: 'extreme'}))")
    writer = open_write_song(page)
    expect(writer.get_by_role("status").first).to_have_text(
        "The language model gone-model you chose before is no longer offered, so the song writer uses chat."
    )
    expect(writer.get_by_role("status").nth(1)).to_have_text(
        "The thinking level extreme you chose before is no longer offered, so the song writer uses Model's default."
    )
    # the request carries what the panel shows; the song itself is not the subject here
    bodies = []

    def answer(route):
        bodies.append(route.request.post_data_json)
        route.fulfill(json={"style": "Synthwave", "lyrics": "[Verse]\nNeon", "raw": ""})

    page.route("**/api/v1/llm/write-song", answer)
    click_write_song(page)
    expect(page.get_by_placeholder(STYLE_FIELD)).to_have_value("Synthwave")
    assert (bodies[0]["llm_model"], bodies[0]["reasoning"], bodies[0]["max_tokens"]) == ("chat", "default", DEFAULT_MAX_TOKENS)


def test_song_stopped_at_the_limit_shows_the_cause(page: Page):
    writer = open_write_song(page)
    # the interface asks for a song of 1024 tokens; the request goes on to the
    # real model with a song of 16 tokens and Max tokens 16, so it stops early
    def shortened(route):
        route.continue_(post_data=json.dumps({**route.request.post_data_json, "max_new_tokens": CUT_TOKENS, "max_tokens": CUT_TOKENS}))

    page.route("**/api/v1/llm/write-song", shortened)
    click_write_song(page)
    alert = page.get_by_role("alert").filter(has_text="The model stopped")
    expect(alert).to_have_text(
        re.compile(rf"^The model stopped at its limit of {CUT_TOKENS} tokens(, \d+ of them for thinking,)? {re.escape(TRUNCATED_END)}$"),
        timeout=REAL_MODEL_SECONDS * 1000,
    )
    details = page.locator("details", has_text="Technical details")
    details.locator("summary").click()
    expect(details.locator("pre")).to_contain_text(f"HTTP 422\nsong_writer.truncated\nmax_tokens: {CUT_TOKENS}")
    expect(page.get_by_placeholder(STYLE_FIELD)).to_have_value("")


def test_max_tokens_below_the_song_shows_the_minimum(page: Page):
    writer = open_write_song(page)
    writer.get_by_label("Max tokens").fill("500")
    click_write_song(page)
    expect_alert(
        page,
        "Max tokens must be a whole number of at least 1024, the length of the song this music model asks for.",
        "HTTP 400\nsong_writer.invalid_max_tokens\nvalue: 500\nminimum: 1024",
    )
    assert sent() == []


def test_offline_browser_says_so(page: Page):
    open_write_song(page)
    page.context.set_offline(True)
    try:
        click_write_song(page)
        expect_alert(page, "Your browser is offline. Connect to the network, then try again.")
    finally:
        page.context.set_offline(False)


def test_unreachable_maestro_says_so(page: Page):
    open_write_song(page)
    page.route("**/api/v1/llm/write-song", lambda route: route.abort())
    click_write_song(page)
    expect_alert(page, "Maestro does not answer. Try again in a few minutes.")


def test_other_http_answer_shows_its_status(page: Page):
    open_write_song(page)
    page.route("**/api/v1/llm/write-song", lambda route: route.fulfill(status=503, body="Service Unavailable", content_type="text/plain"))
    click_write_song(page)
    expect_alert(page, "Song writing failed: Maestro answered with HTTP 503.", "HTTP 503\nhttp\nstatus: 503")


def test_options_that_fail_to_load_show_the_cause(page: Page):
    page.route("**/api/v1/llm/write-song/options", lambda route: route.fulfill(status=500, body="Internal Server Error", content_type="text/plain"))
    writer = open_write_song(page, loaded=False)
    expect(writer.get_by_role("alert")).to_have_text("The song writer settings did not load: Maestro answered with HTTP 500.")
    expect(writer.get_by_label("Language model")).to_be_disabled()


def test_options_that_do_not_arrive_end_after_ten_seconds(page: Page):
    # the request stays open: the route neither answers nor passes it on
    page.route("**/api/v1/llm/write-song/options", lambda route: None)
    writer = open_write_song(page, loaded=False)
    expect(writer.get_by_role("alert")).to_have_text("Maestro did not answer within 10 s. Reload the page to try again.", timeout=20000)
