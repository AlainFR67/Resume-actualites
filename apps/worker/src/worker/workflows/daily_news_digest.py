"""Daily news digest: the five most important stories for the world, France and Alsace.

The workflow fetches three RSS feeds, has a Mistral model pick and summarize the most important
stories of each feed, and returns the digest as markdown, readable directly in the execution
result or in Vibe. Sending the digest by email is opt-in through the `send_email` input: the
recipient must then be configured (see `env.digest`); sending goes through a workspace-secret
SMTP account, so unattended scheduled runs can send without any user being connected.
"""

import asyncio
import html as html_module
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import timedelta
from email.message import EmailMessage
from email.utils import formataddr, parseaddr

from mistralai import workflows
from mistralai.workflows.plugins.mistralai import (
    ChatAssistantWorkflowOutput,
    TextOutput,
)
from pydantic import BaseModel, Field

with workflows.workflow.unsafe.imports_passed_through():
    from env.digest import env as digest_env


_FETCH_TIMEOUT_SECONDS = 30
_FEED_LIMIT = 20
_DEFAULT_PICKS = 5


class FeedItem(BaseModel):
    title: str
    url: str
    summary: str = ""


class NewsPick(BaseModel):
    title: str
    summary: str = Field(description="Résumé en une à deux phrases, en français.")
    url: str


class CategoryPicks(BaseModel):
    picks: list[NewsPick] = Field(min_length=_DEFAULT_PICKS, max_length=_DEFAULT_PICKS)


class DigestInput(BaseModel):
    send_email: bool = False
    recipient_email: str | None = None
    picks_per_category: int = _DEFAULT_PICKS


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = html_module.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _feed_entries(root: ET.Element) -> Iterator[ET.Element]:
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] in ("item", "entry"):
            yield element


def _entry_text(entry: ET.Element, *names: str) -> str:
    for element in entry:
        local = element.tag.rsplit("}", 1)[-1]
        if local in names:
            if local == "content" or element.text is None:
                return _clean_text("".join(element.itertext()))
            return _clean_text(element.text)
    return ""


def _entry_link(entry: ET.Element) -> str:
    for element in entry:
        local = element.tag.rsplit("}", 1)[-1]
        if local == "link":
            href = element.get("href")
            if href:
                return href.strip()
            if element.text and element.text.strip():
                return element.text.strip()
    return ""


def _parse_feed(xml_text: str) -> list[FeedItem]:
    root = ET.fromstring(xml_text)
    items: list[FeedItem] = []
    for entry in _feed_entries(root):
        title = _entry_text(entry, "title")
        if not title:
            continue
        summary = _entry_text(entry, "description", "summary", "content")
        items.append(FeedItem(title=title, url=_entry_link(entry), summary=summary))
    return items


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=60), retry_policy_max_attempts=3
)
async def fetch_feed(url: str, limit: int = _FEED_LIMIT) -> list[FeedItem]:
    """Fetch one RSS or Atom feed and return its newest items."""
    import httpx

    headers = {"User-Agent": "MistralWorkflow/1.0 (news digest reader)"}
    async with httpx.AsyncClient(
        timeout=_FETCH_TIMEOUT_SECONDS, follow_redirects=True
    ) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
    return _parse_feed(response.text)[:limit]


def _picks_prompt(category: str, items: list[FeedItem], count: int) -> str:
    listing = "\n".join(
        f"- {item.title}" + (f" — {item.summary}" if item.summary else "")
        for item in items
    )
    return (
        f"Voici les dernières dépêches de la catégorie « {category} », tirées d'un flux RSS :\n\n"
        f"{listing}\n\n"
        f"Sélectionne les {count} informations les plus importantes de cette liste. "
        "Pour chacune, donne un titre court, un résumé factuel en une à deux phrases en français, "
        "et l'URL de la dépêche correspondante. Ne répète pas deux fois la même information."
    )


_SYSTEM_PROMPT = (
    "Tu es un rédacteur en chef d'une revue de presse quotidienne. "
    "Tu réponds toujours en français, avec des résumés factuels et neutres."
)


def _message_text(content: object) -> str:
    """Extract the text of a chat message, skipping thinking chunks."""
    if isinstance(content, str):
        return content
    parts = []
    for chunk in content or []:
        text = getattr(chunk, "text", None)
        if text:
            parts.append(text)
    return "".join(parts)


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=120), retry_policy_max_attempts=3
)
async def pick_stories(model: str, system_prompt: str, user_prompt: str) -> CategoryPicks:
    """Ask the model to pick the most important stories of one category."""
    from mistralai.client.models import ResponseFormat
    from mistralai.extra import response_format_from_pydantic_model
    from mistralai.workflows.plugins.mistralai.utils import get_mistral_client

    client = get_mistral_client()
    response = await client.chat.complete_async(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=ResponseFormat.model_validate(
            response_format_from_pydantic_model(CategoryPicks)
        ),
    )
    content = response.choices[0].message.content if response.choices else None
    text = _message_text(content)
    if not text:
        raise workflows.WorkflowError("The model returned no content for this category.")
    return CategoryPicks.model_validate_json(text)


def _build_markdown(date_label: str, categories: dict[str, list[NewsPick]]) -> str:
    sections = [f"# Résumé d'actualité — {date_label}"]
    for category, picks in categories.items():
        sections.append(f"\n## {category}\n")
        for pick in picks:
            sections.append(f"- **[{pick.title}]({pick.url})** — {pick.summary}")
    sections.append("\n---\n*Résumé automatique de votre agent Mistral.*")
    return "\n".join(sections)


def _build_html(date_label: str, categories: dict[str, list[NewsPick]]) -> str:
    sections: list[str] = []
    for category, picks in categories.items():
        entries = "".join(
            f'<li><strong><a href="{pick.url}">{html_module.escape(pick.title)}</a></strong>'
            f"<br>{html_module.escape(pick.summary)}</li>"
            for pick in picks
        )
        sections.append(f"<h2>{html_module.escape(category)}</h2><ul>{entries}</ul>")
    body = "".join(sections)
    return (
        f'<html><body style="font-family: sans-serif; max-width: 640px;">'
        f"<h1>Résumé d'actualité — {html_module.escape(date_label)}</h1>{body}"
        f'<p style="color: #888; font-size: 12px;">Résumé automatique envoyé chaque matin à 6h '
        f"par votre agent Mistral.</p></body></html>"
    )


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=60), retry_policy_max_attempts=2
)
def _smtp_diagnostics() -> str:
    """Names-only diagnosis of the workspace-secret path, for a missing-credential error."""
    import os

    enabled = os.environ.get("MISTRAL_SECRETS_ENABLED", "").strip().lower()
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    names: object = "not-queried"
    if api_key and enabled in {"1", "true", "yes", "on"}:
        try:
            from env._mistral_secrets import _PUBLIC_API, _workspace

            names = sorted(_workspace(_PUBLIC_API, api_key)._known_names())
        except Exception as error:
            names = f"listing failed: {type(error).__name__}"
    return (
        f"MISTRAL_SECRETS_ENABLED={enabled!r}, MISTRAL_API_KEY_set={bool(api_key)}, "
        f"workspace_secret_names={names}"
    )


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=60), retry_policy_max_attempts=2
)
async def send_email(subject: str, html_body: str, recipient: str) -> None:
    """Send the digest email through the configured SMTP account."""
    import smtplib

    username = digest_env.smtp_username
    password = digest_env.smtp_password
    if not username or not password:
        raise workflows.WorkflowError(
            "SMTP credentials are missing: set the SMTP_USERNAME and SMTP_PASSWORD workspace "
            "secrets (or local environment variables) so the digest can send its email. "
            f"Diagnostics: {_smtp_diagnostics()}"
        )
    sender_address = digest_env.digest_sender_email or username
    sender = formataddr(parseaddr(sender_address))
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(
        "Ce résumé contient du HTML. Ouvrez-le dans un client de messagerie compatible."
    )
    message.add_alternative(html_body, subtype="html")
    with smtplib.SMTP(digest_env.smtp_host, digest_env.smtp_port, timeout=30) as server:
        server.starttls()
        server.login(username, password)
        server.send_message(message)


@workflows.workflow.define(name="daily_news_digest")
class DailyNewsDigest:
    @workflows.workflow.entrypoint
    async def run(self, data: DigestInput) -> ChatAssistantWorkflowOutput:
        feeds = await asyncio.gather(
            fetch_feed(digest_env.digest_world_feed_url),
            fetch_feed(digest_env.digest_france_feed_url),
            fetch_feed(digest_env.digest_alsace_feed_url),
        )
        categories = {"Monde": feeds[0], "France": feeds[1], "Alsace": feeds[2]}
        count = data.picks_per_category
        picks_by_category: dict[str, list[NewsPick]] = {}
        for category, items in categories.items():
            picks = await pick_stories(
                model=digest_env.digest_model,
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=_picks_prompt(category, items, count),
            )
            picks_by_category[category] = picks.picks

        now = workflows.workflow.now()
        date_label = now.strftime("%d/%m/%Y")
        subject = f"Votre résumé d'actualité du {date_label}"
        markdown = _build_markdown(date_label, picks_by_category)
        html_body = _build_html(date_label, picks_by_category)
        sent_to: str | None = None
        if data.send_email:
            recipient = data.recipient_email or digest_env.digest_recipient_email
            if not recipient:
                raise workflows.WorkflowError(
                    "No recipient configured: pass recipient_email in the input or set "
                    "DIGEST_RECIPIENT_EMAIL in the deployment settings."
                )
            await send_email(subject=subject, html_body=html_body, recipient=recipient)
            sent_to = recipient
        return ChatAssistantWorkflowOutput(
            content=[TextOutput(text=markdown)],
            structuredContent={
                "subject": subject,
                "html": html_body,
                "sent_to": sent_to,
                "categories": {
                    category: [pick.model_dump() for pick in picks]
                    for category, picks in picks_by_category.items()
                },
            },
        )
