import pytest

from council.llm import FakeChat, OllamaChat, extract_json, strip_think


def test_ollama_chat_client_kwargs():
    c = OllamaChat("qwen3.5:9b", base_url="http://x:11434", num_ctx=8192, num_gpu=99, keep_alive=-1)
    kw = c._client_kwargs(0.1, 7)
    assert kw["model"] == "qwen3.5:9b" and kw["temperature"] == 0.1 and kw["seed"] == 7
    assert kw["num_ctx"] == 8192 and kw["num_gpu"] == 99 and kw["keep_alive"] == -1
    # unset options are omitted (portable default)
    kw2 = OllamaChat("m")._client_kwargs(0.1, None)
    assert not ({"num_ctx", "num_gpu", "keep_alive", "seed"} & kw2.keys())


def test_extract_json_fenced():
    text = 'Here is my answer:\n```json\n{"verdict": "correct", "confidence": 0.9}\n```\nDone.'
    assert extract_json(text) == {"verdict": "correct", "confidence": 0.9}


def test_extract_json_bare_with_prose():
    text = 'I think this is fine. {"verdict": "incorrect", "correction": "A[] x"} ok'
    assert extract_json(text)["verdict"] == "incorrect"


def test_extract_json_after_think_block():
    text = '<think>let me reason... {"fake": 1}</think>\n{"verdict": "correct", "confidence": 1.0}'
    out = extract_json(text)
    assert out == {"verdict": "correct", "confidence": 1.0}


def test_extract_json_nested_object():
    text = '{"verdict": "incorrect", "raw": {"a": {"b": 2}}, "confidence": 0.3}'
    out = extract_json(text)
    assert out["raw"]["a"]["b"] == 2


def test_extract_json_none_when_absent():
    assert extract_json("no json here at all") is None
    assert extract_json("") is None


def test_strip_think():
    assert strip_think("<think>secret</think>visible").strip() == "visible"


def test_extract_json_brace_inside_string_value():
    # a correction containing UPPAAL `simulate { ... }` braces must not corrupt extraction
    text = '{"verdict": "incorrect", "correction": "simulate 1 [<=10] { x }", "confidence": 0.4}'
    out = extract_json(text)
    assert out["correction"] == "simulate 1 [<=10] { x }" and out["confidence"] == 0.4


def test_extract_json_broadened_and_unclosed_think():
    assert extract_json('<reasoning>blah</reasoning>{"verdict":"correct"}') == {"verdict": "correct"}
    # unclosed think block with the answer after it is still recovered
    assert extract_json('<think>let me reason {"x":1}\n{"verdict":"incorrect"}')["verdict"] == "incorrect"


def test_extract_json_last_object_wins():
    assert extract_json('{"verdict":"correct"} then revised {"verdict":"incorrect"}')["verdict"] == "incorrect"


def test_fakechat_list_responder():
    fc = FakeChat(['{"verdict": "correct"}', '{"verdict": "incorrect"}'])
    assert fc.chat([{"role": "user", "content": "hi"}], temperature=0.1, seed=1) == '{"verdict": "correct"}'
    assert fc.chat([{"role": "user", "content": "bye"}]) == '{"verdict": "incorrect"}'
    assert len(fc.calls) == 2
    assert fc.calls[0]["seed"] == 1
    with pytest.raises(AssertionError):
        fc.chat([{"role": "user", "content": "x"}])


def test_fakechat_callable_responder():
    fc = FakeChat(lambda messages, t, s: f"temp={t}")
    assert fc.chat([], temperature=0.7) == "temp=0.7"
