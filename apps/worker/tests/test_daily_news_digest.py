"""Tests for the daily news digest workflow, with every external effect mocked."""

import asyncio
from datetime import timedelta

import pytest
import temporalio.client
from mistralai import workflows
from mistralai.client.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    ResponseFormat,
    UsageInfo,
)
from mistralai.workflows.plugins.mistralai import ChatCompletionRequest
from mistralai.workflows.testing import create_test_worker

from worker.workflows.daily_news_digest import (
    CategoryPicks,
    DailyNewsDigest,
    FeedItem,
    NewsPick,
    _parse_feed,
)

RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Première dépêche</title>
    <link>https://example.com/1</link>
    <description>&lt;p&gt;Résumé de la première dépêche&lt;/p&gt;</description>
  </item>
  <item>
    <title>Deuxième dépêche</title>
    <link>https://example.com/2</link>
    <description>Autre résumé</description>
  </item>
</channel></rss>"""

ATOM_SAMPLE = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Une entrée Atom</title>
    <link href="https://example.com/atom-1" rel="alternate"/>
    <summary>Texte du résumé Atom</summary>
  </entry>
</feed>"""


def _item(title: str) -> FeedItem:
    return FeedItem(
        title=title, url=f"https://example.com/{title}", summary=f"Résumé de {title}."
    )


def _picks(titles: list[str]) -> CategoryPicks:
    return CategoryPicks(
        picks=[
            NewsPick(
                title=title,
                summary=f"Résumé de {title}.",
                url=f"https://example.com/{title}",
            )
            for title in titles
        ]
    )


@workflows.activity(name="fetch_feed")
async def _fake_fetch_feed(url: str, limit: int = 20) -> list[FeedItem]:
    feed_titles = {
        "https://www.lemonde.fr/international/rss_full.xml": ["Monde A", "Monde B"],
        "https://www.francetvinfo.fr/france.rss": ["France A", "France B"],
        "https://www.dna.fr/rss": ["Alsace A", "Alsace B"],
    }
    return [_item(title) for title in feed_titles.get(url, [url])][:limit]


@workflows.activity(name="mistralai_chat_parse")
async def _fake_chat_parse(
    params: ChatCompletionRequest, response_format: ResponseFormat
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="test",
        created=0,
        model=params.model,
        object="chat.completion",
        usage=UsageInfo(),
        choices=[
            ChatCompletionChoice(
                index=0,
                finish_reason="stop",
                message=AssistantMessage(
                    content=_picks(
                        ["Info 1", "Info 2", "Info 3", "Info 4", "Info 5"]
                    ).model_dump_json(),
                ),
            )
        ],
    )


def _worker(activities: list) -> None:
    raise NotImplementedError


def test_parse_feed_rss() -> None:
    items = _parse_feed(RSS_SAMPLE)
    assert [item.title for item in items] == ["Première dépêche", "Deuxième dépêche"]
    assert items[0].url == "https://example.com/1"
    assert items[0].summary == "Résumé de la première dépêche"


def test_parse_feed_atom() -> None:
    items = _parse_feed(ATOM_SAMPLE)
    assert [item.title for item in items] == ["Une entrée Atom"]
    assert items[0].url == "https://example.com/atom-1"
    assert items[0].summary == "Texte du résumé Atom"


async def test_default_run_returns_digest_without_sending(temporal_env) -> None:
    sent: list[str] = []

    @workflows.activity(name="send_email")
    async def fake_send_email(subject: str, html_body: str, recipient: str) -> None:
        sent.append(recipient)  # pragma: no cover

    async with create_test_worker(
        temporal_env,
        workflows=[DailyNewsDigest],
        activities=[_fake_fetch_feed, _fake_chat_parse, fake_send_email],
    ):
        handle = await temporal_env.client.start_workflow(
            "daily_news_digest",
            {},
            id="test-digest-no-email",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=20),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    text = result["content"][0]["text"]
    structured = result["structuredContent"]
    assert result["content"][0]["type"] == "text"
    assert text.startswith("# Résumé d'actualité — ")
    assert "[Info 1](https://example.com/Info 1)" in text
    assert sorted(structured["categories"]) == ["Alsace", "France", "Monde"]
    for picks in structured["categories"].values():
        assert [pick["title"] for pick in picks] == [f"Info {i}" for i in range(1, 6)]
    assert structured["sent_to"] is None
    assert "<html>" in structured["html"]
    assert sent == []


async def test_send_email_input_sends_to_the_requested_recipient(temporal_env) -> None:
    sent: list[str] = []

    @workflows.activity(name="send_email")
    async def fake_send_email(subject: str, html_body: str, recipient: str) -> None:
        sent.append(recipient)

    async with create_test_worker(
        temporal_env,
        workflows=[DailyNewsDigest],
        activities=[_fake_fetch_feed, _fake_chat_parse, fake_send_email],
    ):
        handle = await temporal_env.client.start_workflow(
            "daily_news_digest",
            {"send_email": True, "recipient_email": "moi@example.com"},
            id="test-digest-send",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=20),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    assert result["structuredContent"]["sent_to"] == "moi@example.com"
    assert sent == ["moi@example.com"]


async def test_send_email_without_recipient_fails(temporal_env) -> None:
    sent: list[str] = []

    @workflows.activity(name="send_email")
    async def fake_send_email(subject: str, html_body: str, recipient: str) -> None:
        sent.append(recipient)  # pragma: no cover

    async with create_test_worker(
        temporal_env,
        workflows=[DailyNewsDigest],
        activities=[_fake_fetch_feed, _fake_chat_parse, fake_send_email],
    ):
        handle = await temporal_env.client.start_workflow(
            "daily_news_digest",
            {"send_email": True},
            id="test-digest-no-recipient",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=20),
        )
        with pytest.raises(temporalio.client.WorkflowFailureError):
            await asyncio.wait_for(handle.result(), timeout=15)
    assert sent == []
