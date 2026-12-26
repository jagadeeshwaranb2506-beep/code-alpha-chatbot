"""Unit and Flask API tests for the CodeAlpha Chatbot for FAQs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as flask_module
from chatbot_engine import FAQChatbot
from nlp_pipeline import preprocess_text


@pytest.fixture(scope="module")
def bot() -> FAQChatbot:
    return FAQChatbot(download_nltk=False)


def test_preprocess_cleans_and_lemmatizes():
    result = preprocess_text("Why won't my orders connect to Wi-Fi?!")
    assert "not" in result.tokens
    assert "order" in result.tokens
    assert "connect" in result.tokens
    assert "wi" in result.tokens
    assert "fi" in result.tokens
    assert "?" not in result.cleaned


def test_loads_curated_faqs(bot: FAQChatbot):
    assert len(bot.faqs) == 24
    assert "Orders & Tracking" in bot.list_categories()


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("Hello!", "greeting"),
        ("Hi there!", "greeting"),
        ("Thank you!", "gratitude"),
        ("Thanks a lot", "gratitude"),
        ("Goodbye", "farewell"),
        ("help", "help"),
    ],
)
def test_conversational_intents(bot: FAQChatbot, query: str, expected_intent: str):
    response = bot.answer_query(query)
    assert response.intent == expected_intent
    assert response.confidence == 1.0


@pytest.mark.parametrize(
    ("query", "expected_question_fragment"),
    [
        ("Where is my package and how do I track it?", "track my order status"),
        ("Where is my parcel?", "track my order status"),
        ("How many days to get my money back for a refund?", "receive my refund"),
        ("My gadget won't pair with bluetooth or wifi", "Wi-Fi or Bluetooth"),
        ("I forgot my login password, how to reset?", "reset my forgotten password"),
        ("Do I get free delivery over 50 dollars?", "free shipping"),
        ("Do you deliver to Canada?", "ship internationally"),
        ("Can I pay with Apple Pay or UPI?", "payment methods"),
        ("My credit card was declined", "payment declined or failed"),
        ("Does NovaCare+ cover liquid damage?", "covered under the product warranty"),
        ("What is your toll-free phone number?", "speak with a human support agent"),
    ],
)
def test_cosine_similarity_faq_matching(
    bot: FAQChatbot, query: str, expected_question_fragment: str
):
    response = bot.answer_query(query)
    assert response.intent == "faq_match"
    assert response.matched_question is not None
    assert expected_question_fragment.lower() in response.matched_question.lower()
    assert response.confidence >= bot.threshold


def test_out_of_domain_fallback(bot: FAQChatbot):
    response = bot.answer_query("How do I bake a chocolate birthday cake?")
    assert response.intent == "fallback"
    assert response.matched_question is None
    assert len(response.suggestions) == 3


def test_empty_query_raises(bot: FAQChatbot):
    with pytest.raises(ValueError):
        bot.answer_query("   ")


def test_add_faq_reindexes_immediately():
    local_bot = FAQChatbot(download_nltk=False)
    created = local_bot.add_faq(
        question="Do you offer student discounts?",
        answer="Yes, verified students receive 15% off with a valid .edu email.",
        category="Discounts",
        tags=["student", "edu", "academic discount"],
    )
    assert created["category"] == "Discounts"

    response = local_bot.answer_query("Is there any student discount for edu emails?")
    assert response.intent == "faq_match"
    assert response.matched_question == "Do you offer student discounts?"


def test_flask_api_endpoints():
    app = flask_module.create_app(download_nltk=False)
    app.config["TESTING"] = True
    client = app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"NovaBot FAQ Assistant" in home.data

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    faqs_resp = client.get("/api/faqs")
    assert faqs_resp.status_code == 200
    assert len(faqs_resp.get_json()["faqs"]) == 24

    bad_chat = client.post("/api/chat", json={"message": "   "})
    assert bad_chat.status_code == 400

    ok_chat = client.post("/api/chat", json={"message": "How do I track my order?"})
    assert ok_chat.status_code == 200
    payload = ok_chat.get_json()
    assert payload["intent"] == "faq_match"
    assert "My Orders" in payload["reply"]

    null_faq = client.post(
        "/api/faqs",
        json={"question": None, "answer": None, "tags": None},
    )
    assert null_faq.status_code == 400

    bad_tags_faq = client.post(
        "/api/faqs",
        json={"question": "Valid?", "answer": "Valid answer.", "tags": 123},
    )
    assert bad_tags_faq.status_code == 400

    create_resp = client.post(
        "/api/faqs",
        json={
            "question": "Can I buy a digital gift card?",
            "answer": "Yes, e-gift cards are available from $10 to $500.",
            "category": "Gift Cards",
            "tags": "gift card, voucher",
        },
    )
    assert create_resp.status_code == 201
    assert create_resp.get_json()["faq"]["category"] == "Gift Cards"
