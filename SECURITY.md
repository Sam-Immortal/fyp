# ScamGuard security notes

## What protects what

| Area | Protection |
|---|---|
| Passwords | Stored only as PBKDF2-SHA256 hashes |
| Login | 5 wrong passwords per account (30 per IP) in 15 minutes -> HTTP 429 |
| Access token | 15-minute JWT, tied to a session id (`sid`); stops working the moment the session is revoked |
| Refresh token | Random, 7 days, stored only as a SHA-256 hash, rotated on every use |
| Reuse detection | Replaying an already-used refresh token ends the whole session |
| Logout | Revokes the whole session (refresh and access token) |
| Cleanup | Expired refresh tokens are deleted daily (03:17) by the scheduler |
| Audio WebSocket | Token sent in the `Authorization` header, never in the URL |
| Phone storage | Tokens and queued SMS encrypted with an Android Keystore AES-256-GCM key |
| Transport | Release app = HTTPS/WSS only. Debug app allows plain HTTP for local testing |
| Secrets | `JWT_SECRET` has no default. Staging/production refuse to start with a weak secret or `CORS_ORIGINS=*` |
| Data separation | Every query is filtered by the user id taken from the verified token |

## Set up (one time)

1. `infra/.env`: copy `.env.example` and set `JWT_SECRET`:
   `python -c "import secrets; print(secrets.token_urlsafe(48))"`
2. Restart the stack so the migration `0003` (adds `refresh_tokens.family_id`) runs:
   `docker compose up -d --build`
3. Everyone is logged out once (old tokens have no session id). Log in again.

## HTTPS

Plain HTTP is fine only for local debug builds. For anything else use HTTPS:

* **Tailscale (easiest):** on the backend machine run
  `tailscale serve --bg --https=443 http://localhost:8000`
  then use `https://<machine>.<tailnet>.ts.net` and `wss://<machine>.<tailnet>.ts.net`.
* **Your own domain:** set `SCAMGUARD_HOST` in `infra/.env`, then
  `docker compose -f docker-compose.yml -f docker-compose.tls.yml up -d` (Caddy gets a free certificate).

Build the app with `SCAMGUARD_API_BASE_URL=https://...` and `SCAMGUARD_WS_URL=wss://...`
(in `%USERPROFILE%\.gradle\gradle.properties`). A release build rejects `http://`.

## Known limits

* The login throttle lives in the API process's memory (resets on restart; per process if you run several).
* Locking by account means someone can deliberately lock a user out for 15 minutes.
* If a rotate response is lost on a bad network and the app retries with the old token, reuse detection logs that user out. They just sign in again.
* An audio stream that is already open keeps running after its access token expires; the token is checked when the stream connects.
