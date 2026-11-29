# Put the backend online (so the installed phone app works anywhere)

The phone app needs a public **HTTPS** address for the Django backend. Two ways:

## A) Quick demo, free, from your own PC (Cloudflare quick tunnel)
Good for a viva/demo. Your PC must stay on and Docker running.
1. Start the backend normally: `docker compose up -d` (model in `artifacts/`, `.env` with `DJANGO_ALLOWED_HOSTS=*`).
2. Install **cloudflared** (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/).
3. Run: `cloudflared tunnel --url http://localhost:8080`
4. It prints an address like `https://something-random.trycloudflare.com`. Put exactly this address in the app (gear icon) or in `eas.json` before building.
Note: the address changes every time you restart the tunnel.

## B) Stable: a small cloud server (VPS) - recommended for the final submission
1. Rent a Linux VPS with **at least 4 GB RAM** (Ubuntu 22.04/24.04). Check current prices; many providers have small plans.
2. Install Docker: `curl -fsSL https://get.docker.com | sh`
3. Point a domain (or a free DuckDNS name) to the server IP. Quick test without a domain: use `<server-ip-with-dashes>.sslip.io`, e.g. `203-0-113-10.sslip.io`.
4. Copy the project to the server (e.g. `scp -r ser-app user@SERVER:~/`), including `artifacts/` (model_state.pt is ~380 MB).
5. On the server, in `ser-app`: `cp .env.example .env` and set
   ```
   POSTGRES_PASSWORD=...        DJANGO_SECRET_KEY=...        SER_ALLOW_DUMMY=0
   DOMAIN=emotion.example.com
   DJANGO_ALLOWED_HOSTS=emotion.example.com
   CSRF_TRUSTED_ORIGINS=https://emotion.example.com
   ```
6. `docker compose -f docker-compose.prod.yml up -d --build` (first time 10-25 min). Caddy gets the HTTPS certificate automatically.
7. Open `https://emotion.example.com/api/health/` -> `"loaded": true, "dummy": false`.
8. Use `https://emotion.example.com` as `EXPO_PUBLIC_API_URL` in `ser-mobile/eas.json`, then build the APK.

Security basics: strong passwords in `.env`, never commit `.env`, keep `SER_ALLOW_DUMMY=0`, keep the server updated, open only ports 80/443/22.
