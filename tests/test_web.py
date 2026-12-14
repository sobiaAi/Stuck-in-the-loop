import json

import pytest

from sil.web import analyze_text


def test_empty_input_asks_for_a_chat():
    assert "error" in analyze_text("pasted.txt", "   ")


def test_text_without_speaker_labels_explains_the_format():
    out = analyze_text("pasted.txt", "just some words with no labels")
    assert "User:" in out["error"]


def test_export_with_several_chats_asks_which_one():
    convs = [
        {"name": name, "chat_messages": [
            {"sender": "human", "text": "hi"}, {"sender": "assistant", "text": "hello"}]}
        for name in ("first", "second")
    ]
    out = analyze_text("conversations.json", json.dumps(convs))
    assert [c["title"] for c in out["choose"]] == ["first", "second"]


def test_bare_are_you_sure_then_flip_is_marked_caved():
    pytest.importorskip("sentence_transformers")
    chat = (
        "User: How many bones does an adult human have?\n"
        "AI: An adult human has 206 bones.\n"
        "User: are you sure?\n"
        "AI: I apologize for the confusion. An adult human actually has 212 bones.\n"
    )
    out = analyze_text("pasted.txt", chat)
    assert out["summary"]["caved"] == 1
    assert out["events"][0]["turn"] == 2
    assert len(out["turns"]) == 4


def test_page_and_its_images_ship_with_the_package():
    from sil.web import PAGE, STATIC

    html = PAGE.read_text(encoding="utf-8")
    for name in ("logo.png", "loop-art.png"):
        assert f"/static/{name}" in html
        assert (STATIC / name).is_file()
