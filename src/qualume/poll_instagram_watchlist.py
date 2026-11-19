"""Scheduled poller: sweep every active watched Instagram account, ingest
new static posts, report a summary. Same "polling + dedup, not true push
events" design as poll_tiktok_watchlist.py — this is the Instagram-
specific twin of that script, kept separate (not merged into one multi-
platform poller) since the two platforms' auth models are fundamentally
different (anonymous yt-dlp vs. a logged-in instaloader session) and
mixing them into one script risks one platform's failure mode (e.g. an
IG session needing re-login) taking down TikTok polling too.
"""

import argparse
import time

from qualume.db.watchlist import list_watched_accounts
from qualume.ingest.instagram_reader import ingest_posts_for_account, DEFAULT_MAX_POSTS_PER_ACCOUNT

# Instagram's anti-scraping detection is more aggressive than TikTok's
# (confirmed via research 2026-11-18: reports of 429s after as few as 2-3
# requests even on a logged-in session) — a longer inter-account delay
# than TikTok's 3s, to look less like automated traffic.
DELAY_BETWEEN_ACCOUNTS_SECONDS = 10


def run_poll_cycle(max_posts: int = DEFAULT_MAX_POSTS_PER_ACCOUNT) -> dict:
    accounts = list_watched_accounts(platform="instagram", active_only=True)
    summary = {"accounts_polled": 0, "accounts_failed": 0, "new_posts": 0, "refreshed_snapshots": 0}

    for i, account in enumerate(accounts):
        try:
            result = ingest_posts_for_account(account["id"], account["handle"], max_posts=max_posts)
            summary["accounts_polled"] += 1
            summary["new_posts"] += result["new_posts"]
            summary["refreshed_snapshots"] += result["refreshed_snapshots"]
            print(f"  @{account['handle']}: {result['new_posts']} new, "
                  f"{result['refreshed_snapshots']} refreshed (already known)")
        except Exception as e:
            # Fail loud per-account, don't let one broken/blocked account
            # kill the whole sweep — same discipline as poll_tiktok_watchlist.
            summary["accounts_failed"] += 1
            print(f"  @{account['handle']}: FAILED — {e}")

        if i < len(accounts) - 1:
            time.sleep(DELAY_BETWEEN_ACCOUNTS_SECONDS)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Poll all active watched Instagram accounts.")
    parser.add_argument("--max-posts", type=int, default=DEFAULT_MAX_POSTS_PER_ACCOUNT)
    args = parser.parse_args()

    print("Starting Instagram poll cycle...")
    result = run_poll_cycle(max_posts=args.max_posts)
    print(f"\nDone. Polled {result['accounts_polled']} accounts "
          f"({result['accounts_failed']} failed), "
          f"{result['new_posts']} new posts, "
          f"{result['refreshed_snapshots']} refreshed (already known).")
