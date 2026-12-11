# AI_bits-and-pieces

Notes, guides and small automations on AI, by **Shaheen Khan** · AI_Labs.

## Contents

| Path | What it is |
|---|---|
| [`LLM_INTERNALS.md`](LLM_INTERNALS.md) | A from-scratch textbook on how LLMs work: tokenization, embeddings, attention, training, inference |
| [`linkedin/`](linkedin/) | A free LinkedIn auto-poster: GitHub Actions + LinkedIn's official API |

## LinkedIn auto-poster

A GitHub Action runs twice a week, **Tuesday and Thursday at 10:00 AM IST**. If at least 24 hours have passed since the last post, it publishes the next post from `linkedin/queue/` (text plus image) and records it in `linkedin/state.json`.

```
linkedin/
├── post_to_linkedin.py     # the poster
├── state.json              # what has been posted (updated by the Action)
└── queue/
    └── 01-some-topic/
        ├── post.txt        # post text; #Hashtags become real hashtags
        ├── image.png       # 1080×1350 graphic
        └── alt.txt         # image description for accessibility
```

### Setup (one time)

1. Create a LinkedIn developer app with the **Share on LinkedIn** and **Sign In with LinkedIn using OpenID Connect** products.
2. Generate a token with the scopes `openid`, `profile` and `w_member_social`.
3. In this repo: **Settings → Secrets and variables → Actions → New repository secret**, named `LINKEDIN_ACCESS_TOKEN`.

### Running it by hand

**Actions → LinkedIn auto-post → Run workflow**, then choose:

- `dry-run`: shows the next post; nothing is published
- `check-token`: confirms the token works and whose profile it posts to
- `post-now`: publishes the next post immediately

### Maintenance

- **The token expires every 60 days.** Generate a new one and update the secret. Runs fail (and GitHub emails you) when it has expired.
- **Refilling the queue:** add folders numbered after the last one (`16-…`, `17-…`). Runs fail with "queue is empty" when nothing is left.
- **Skipping a post:** delete its folder before it's published.
- **Hashtags:** use letters and numbers only (`#AILabs`, not `#AI_Labs`).
