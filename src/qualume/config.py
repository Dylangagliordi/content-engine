import os
from dotenv import load_dotenv

load_dotenv()

POSTGRES_HOST = os.environ.get("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.environ.get("POSTGRES_PORT", "5433"))
POSTGRES_DB = os.environ.get("POSTGRES_DB", "qualume")
POSTGRES_USER = os.environ.get("POSTGRES_USER", "qualume")
POSTGRES_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
# GEMINI_API_KEY is read at call time in qualume.annotate.gemini_watcher (not
# here) so a missing key only fails the video-annotation stage, loudly.
#
# IG_SCRAPE_USERNAME / IG_SCRAPE_PASSWORD are read at call time in
# qualume.ingest.instagram_reader (not here), same reasoning — only the
# Instagram ingestion path fails if missing. MUST be a separate/secondary
# Instagram account dedicated to scraping, never greenbabe (the real
# business account) — see instagram_reader.py's module docstring and
# roadmap-master.md Part 3, decision #1.
