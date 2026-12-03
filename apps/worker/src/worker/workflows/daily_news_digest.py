"""Daily news digest: the five most important stories for the world, France and Alsace.

The workflow fetches three RSS feeds and today's Strasbourg forecast, has a Mistral model pick
and summarize the most important stories of each feed, and returns the digest as markdown,
readable directly in the execution result or in Vibe. Sending the digest by email is opt-in
through the `send_email` input: the recipient must then be configured (see `env.digest`); the
styled HTML email ends with the weather, and sending goes through a workspace-secret SMTP
account, so unattended scheduled runs can send without any user being connected.
"""

import asyncio
import html as html_module
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import datetime, timedelta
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


class WeatherInfo(BaseModel):
    temp_max: float
    temp_min: float
    conditions: str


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


_STRASBOURG_WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast?latitude=48.5833&longitude=7.7458"
    "&daily=temperature_2m_max,temperature_2m_min,weather_code"
    "&timezone=Europe%2FParis&forecast_days=1"
)
_WMO_CONDITIONS = {
    0: "Ciel dégagé",
    1: "Plutôt dégagé",
    2: "Partiellement nuageux",
    3: "Ciel couvert",
    45: "Brouillard",
    48: "Brouillard givrant",
    51: "Bruine légère",
    53: "Bruine",
    55: "Bruine dense",
    56: "Bruine verglaçante",
    57: "Bruine verglaçante dense",
    61: "Pluie faible",
    63: "Pluie",
    65: "Pluie forte",
    66: "Pluie verglaçante",
    67: "Pluie verglaçante forte",
    71: "Neige faible",
    73: "Neige",
    75: "Neige forte",
    77: "Grains de neige",
    80: "Averses de pluie",
    81: "Averses de pluie",
    82: "Fortes averses de pluie",
    85: "Averses de neige",
    86: "Fortes averses de neige",
    95: "Orage",
    96: "Orage avec grêle",
    99: "Orage avec forte grêle",
}


@workflows.activity(
    start_to_close_timeout=timedelta(seconds=30), retry_policy_max_attempts=1
)
async def fetch_weather() -> WeatherInfo:
    """Fetch today's Strasbourg forecast from the open Open-Meteo API."""
    import httpx

    async with httpx.AsyncClient(timeout=_FETCH_TIMEOUT_SECONDS) as client:
        response = await client.get(_STRASBOURG_WEATHER_URL)
        response.raise_for_status()
    daily = response.json()["daily"]
    code = int(daily["weather_code"][0])
    return WeatherInfo(
        temp_max=float(daily["temperature_2m_max"][0]),
        temp_min=float(daily["temperature_2m_min"][0]),
        conditions=_WMO_CONDITIONS.get(code, "Conditions variables"),
    )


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


_FRENCH_DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
_FRENCH_MONTHS = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]


def _french_date(now: datetime) -> str:
    return f"{_FRENCH_DAYS[now.weekday()]} {now.day} {_FRENCH_MONTHS[now.month - 1]} {now.year}"


def _build_markdown(
    date_label: str, categories: dict[str, list[NewsPick]], weather: WeatherInfo | None
) -> str:
    sections = [f"# Résumé d'actualité — {date_label}"]
    for category, picks in categories.items():
        sections.append(f"\n## {category}\n")
        for index, pick in enumerate(picks, 1):
            sections.append(f"{index}. **[{pick.title}]({pick.url})** — {pick.summary}")
    if weather is not None:
        sections.append(
            f"\n## ⛅ Météo à Strasbourg aujourd'hui\n\n"
            f"{weather.temp_min:.0f} à {weather.temp_max:.0f} °C, {weather.conditions.lower()} "
            "(source : Open-Meteo)."
        )
    sections.append("\n---\n*Résumé automatique de votre agent Mistral.*")
    return "\n".join(sections)


def _build_text(
    date_label: str, categories: dict[str, list[NewsPick]], weather: WeatherInfo | None
) -> str:
    lines = [f"RÉSUMÉ D'ACTUALITÉ — {date_label}"]
    for category, picks in categories.items():
        lines.append(f"\n{category.upper()}")
        for index, pick in enumerate(picks, 1):
            lines.append(f"{index}. {pick.title} — {pick.summary} ({pick.url})")
    if weather is not None:
        lines.append(
            f"\nMÉTÉO À STRASBOURG AUJOURD'HUI : {weather.temp_min:.0f} à "
            f"{weather.temp_max:.0f} °C, {weather.conditions.lower()} (Open-Meteo)."
        )
    return "\n".join(lines)


def _build_html(
    date_label: str, categories: dict[str, list[NewsPick]], weather: WeatherInfo | None
) -> str:
    section_styles = {
        "Monde": ("🌍 MONDE", "#eaf2fb", "#1a4f8b"),
        "France": ("🇫🇷 FRANCE", "#eef0fb", "#4338ca"),
        "Alsace": ("🥨 ALSACE", "#fdeee9", "#b4531f"),
    }
    sections: list[str] = []
    for category, picks in categories.items():
        label, background, color = section_styles.get(
            category, (category.upper(), "#f3f4f6", "#374151")
        )
        entries = "".join(
            f'<p style="margin:0 0 14px;font-size:15px;line-height:1.55;">'
            f'<b>{index}. <a href="{html_module.escape(pick.url)}" '
            f'style="color:inherit;text-decoration:none;">{html_module.escape(pick.title)}</a></b>'
            f'<br><span style="color:#4b5563">{html_module.escape(pick.summary)}</span></p>'
            for index, pick in enumerate(picks, 1)
        )
        sections.append(
            f'<h2 style="background:{background};color:{color};padding:8px 12px;'
            f'border-radius:8px;font-size:16px;margin:24px 0 12px;">{label}</h2>{entries}'
        )
    weather_block = ""
    if weather is not None:
        weather_block = (
            '<h2 style="background:#f6f8fb;border:1px solid #e2e8f0;padding:8px 12px;'
            'border-radius:8px;font-size:16px;margin:24px 0 12px;">'
            "⛅ MÉTÉO À STRASBOURG AUJOURD'HUI</h2>"
            '<div style="background:#f6f8fb;border:1px solid #e2e8f0;border-radius:8px;padding:14px;">'
            f'<span style="font-size:26px;font-weight:bold;">{weather.temp_min:.0f} °C / '
            f'{weather.temp_max:.0f} °C</span><br>'
            f'<span style="color:#4b5563">{html_module.escape(weather.conditions)} · '
            "Source : Open-Meteo</span></div>"
        )
    return (
        '<html><head><meta name="viewport" content="width=device-width, initial-scale=1"></head>'
        '<body style="font-family: Arial, sans-serif;margin:0;padding:16px;">'
        '<div style="background:#14365c;color:#ffffff;border-radius:10px;padding:18px 20px;">'
        '<h1 style="margin:0;font-size:20px;">📰 Votre résumé d\'actualité</h1>'
        f'<p style="margin:4px 0 0;font-size:14px;opacity:.85;">{html_module.escape(date_label)}</p></div>'
        + "".join(sections)
        + weather_block
        + '<p style="color:#9ca3af;font-size:12px;margin-top:24px;">'
        "Sources : Le Monde, franceinfo, DNA (flux RSS) · "
        "Résumé généré par votre agent d'actualités.</p></body></html>"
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
async def send_email(subject: str, html_body: str, text_body: str, recipient: str) -> None:
    """Send the digest email through the configured SMTP account."""
    import logging
    import smtplib

    username = " ".join((digest_env.smtp_username or "").split())
    password = "".join((digest_env.smtp_password or "").split())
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
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")
    logging.getLogger(__name__).warning(
        "smtp credential shape: username=%r password_length=%d "
        "password_is_gmail_app_password=%s",
        username,
        len(password),
        bool(re.fullmatch(r"[a-z]{16}", password)),
    )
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
        date_label = _french_date(now)
        subject = f"Votre résumé d'actualité du {date_label}"
        weather: WeatherInfo | None = None
        try:
            weather = await fetch_weather()
        except Exception:
            weather = None
        markdown = _build_markdown(date_label, picks_by_category, weather)
        html_body = _build_html(date_label, picks_by_category, weather)
        text_body = _build_text(date_label, picks_by_category, weather)
        sent_to: str | None = None
        if data.send_email:
            recipient = data.recipient_email or digest_env.digest_recipient_email
            if not recipient:
                raise workflows.WorkflowError(
                    "No recipient configured: pass recipient_email in the input or set "
                    "DIGEST_RECIPIENT_EMAIL in the deployment settings."
                )
            await send_email(
                subject=subject,
                html_body=html_body,
                text_body=text_body,
                recipient=recipient,
            )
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
