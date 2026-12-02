"""Settings for the daily news digest workflow."""

from typing import Annotated

from env._base import BaseEnv
from env._mistral_secrets import WorkspaceSecret


class Env(BaseEnv):
    # Model used to pick and summarize the stories of each category.
    digest_model: str = "mistral-large-latest"
    # RSS feeds the digest reads each morning. Override in `.env` or the deployment settings.
    digest_world_feed_url: str = "https://www.lemonde.fr/international/rss_full.xml"
    digest_france_feed_url: str = "https://www.francetvinfo.fr/france.rss"
    digest_alsace_feed_url: str = "https://www.dna.fr/rss"
    # Where the digest is sent. `digest_recipient_email` accepts several comma-separated addresses.
    digest_recipient_email: str | None = None
    digest_sender_email: str | None = None
    # SMTP account the digest sends through. The credentials come from workspace secrets.
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: Annotated[str | None, WorkspaceSecret()] = None
    smtp_password: Annotated[str | None, WorkspaceSecret()] = None


env = Env()
