# Deploying

**Status: these steps have not been carried out.** CI builds the Docker image and checks that it starts; nothing is hosted.

## What the host needs

The app loads PyTorch and two small models. Peak memory was about **820 MB** in one measurement (Windows, demo mode, one search), so plan for **2 GB of RAM** to leave headroom. Typical 512 MB free web tiers are too small, and serverless platforms such as Vercel are not suitable.

Check each provider's current free-tier terms before relying on them.

## Option A: Hugging Face Spaces (needs a paid plan)

As of 2026-11-29, creating a Docker Space requires a paid plan (PRO for personal accounts), although the CPU Basic hardware has no hourly charge. Static Spaces are free but cannot run this app. See the [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) and [pricing](https://huggingface.co/pricing).

1. Create a Space with the **Docker** SDK.
2. Spaces expects `Dockerfile` at the repository root and a settings block at the top of `README.md`. In the Space's copy only:

   ```bash
   cp docker/Dockerfile Dockerfile
   ```

   Put this at the very top of the Space's `README.md`:

   ```yaml
   ---
   title: FinSight AI
   sdk: docker
   app_port: 8000
   ---
   ```

3. In Space settings add the **secret** `GROQ_API_KEY`.
4. Add the **variable** `DEMO_MODE=true`. Optionally set `API_KEYS` (a secret) so you can still sign in as owner through the API.
5. Push, wait for the build, open the Space URL.

Chat history and caches are lost when the Space restarts, because the Space's disk is temporary. The sample reports are indexed again at startup.

## Option B: any VM or container host

```bash
docker compose up -d --build
```

`docker-compose.yml` publishes the port on `127.0.0.1` only. Put a TLS reverse proxy (Caddy, Nginx) in front before exposing it. The `finsight-var` volume keeps documents and chats.

## Environment variables

See [.env.example](../.env.example). Needed to serve answers: `GROQ_API_KEY` (or `OPENAI_API_KEY`), and either `API_KEYS` or `DEMO_MODE=true`.

## Before sharing a public link

- Use a Groq key made only for the demo, so it can be revoked on its own.
- Keep `DEMO_MODE=true`: visitors cannot upload, delete or evaluate.
- Behind a proxy every visitor can appear to come from one address, so the per-minute demo limit is shared. `DEMO_CHATS_PER_DAY` caps total use.
- Tell visitors not to type personal data; their questions are stored with their chat.

## What can go wrong

| Symptom | Cause |
|---|---|
| Startup error "API_KEYS is not set" | Neither `API_KEYS` nor `DEMO_MODE=true` was set |
| Answers say no language model answered | Key missing or wrong, or free-tier limit reached |
| `429` in the demo | Per-minute or daily demo limit |
| First question is slow | Models load on first use |
| Container is killed | Not enough memory |
