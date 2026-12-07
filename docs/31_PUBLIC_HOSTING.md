# VHAGAR public hosting: vhagar.lillieearthintelligence.com

Version 1.0, 7 December 2026. Status: ready to deploy. Nothing below is live until you run it.

## What this sets up

| Part | Where | How it updates |
|---|---|---|
| Product page | `lillieearthintelligence.com/us/vhagar.html` (PipelineWatch_NG `landing/us/vhagar.html`) | `git push origin main` in PipelineWatch_NG (Cloudflare Pages) |
| Live console | `vhagar.lillieearthintelligence.com` | `git push prod main` in VHAGAR (Hetzner VPS, Docker) |
| Live data | GitHub release `live-snapshot` | `live-snapshot` workflow, every 30 minutes |

The console runs as a second container on the same Hetzner VPS as the Lillie dashboard. It is
reached through the same Cloudflare Tunnel, so the VPS still has zero open web ports. The
container is limited to 1 GB RAM and 1 CPU, so public traffic cannot starve the dashboard.

## Public mode

`deploy/vps/docker-compose.yml` sets `VHAGAR_PUBLIC=1`. In public mode (serve/vhagar_api.py):

- `/api/debug/*`, `/docs`, `/redoc`, `/openapi.json`, `/parcel` and `/api/parcel/*` return 404.
- Portfolio uploads to `/api/intersect` and `/api/evidence_pack` are capped at 500 locations
  (`VHAGAR_PUBLIC_MAX_PORTFOLIO`).
- `/` redirects to `/console`.
- The console opens on the new US South region (Texas to Virginia), shows only the Observed
  tier, hides the experimental Spread tab, and shows only the Fire Weather Index in the
  fire-danger strip. The research ignition and burned-area models stay in the internal console
  (the image does not carry the trained danger artifacts, so `/v1/danger` there returns demo
  values; public mode does not display them).

Public mode is off unless the variable is set, so Render and local runs are unchanged.
Tests: `tests/test_serve_public.py`.

## One-time setup on the VPS

Run as the `deploy` user (same server as docs/LILLIE_DEPLOY.md in PipelineWatch_NG).

1. Bare repo and deploy hook:

   ```bash
   mkdir -p ~/repos/vhagar.git ~/vhagar
   cd ~/repos/vhagar.git && git init --bare
   ```

   Copy `deploy/vps/post-receive` from this repository into `~/repos/vhagar.git/hooks/post-receive`
   (for example, paste it with `nano`), then:

   ```bash
   chmod +x ~/repos/vhagar.git/hooks/post-receive
   ```

2. Server secrets (after the first push in step 3 creates `~/vhagar/deploy/vps`; the first push
   stops with "deploy/vps/.env is missing", which is expected):

   ```bash
   cd ~/vhagar/deploy/vps
   cp .env.example .env
   nano .env            # set VHAGAR_MAPBOX_TOKEN=pk....
   docker compose up -d --build
   docker compose ps    # vhagar-public should be "healthy" after about a minute
   curl -s http://127.0.0.1:8100/api/health
   ```

3. From the laptop (PowerShell):

   ```powershell
   cd C:\Users\taylo\VHAGAR
   git remote add prod deploy@<server-ip>:repos/vhagar.git
   git push prod main
   ```

4. Cloudflare Tunnel: add the hostname above the catch-all rule in
   `/home/deploy/.cloudflared/config.yml`:

   ```yaml
   ingress:
     - hostname: dashboard.lillieearthintelligence.com
       service: http://localhost:8000
     - hostname: vhagar.lillieearthintelligence.com
       service: http://localhost:8100
     - service: http_status:404
   ```

   Then:

   ```bash
   cloudflared tunnel route dns lillie-prod vhagar.lillieearthintelligence.com
   sudo systemctl restart cloudflared
   ```

   If the tunnel is managed from the Cloudflare dashboard instead of the file: Zero Trust,
   Networks, Tunnels, `lillie-prod`, Public hostname, Add: subdomain `vhagar`, domain
   `lillieearthintelligence.com`, service `HTTP` `localhost:8100`.

5. Cloudflare Access: the console is public. Confirm that no Access application covers
   `vhagar.lillieearthintelligence.com` (for example a wildcard `*.lillieearthintelligence.com`).
   The dashboard admin gate is scoped to `dashboard.../admin` and does not apply here.

6. Mapbox: add `https://vhagar.lillieearthintelligence.com` to the token's allowed URLs.

7. Recommended edge protection (Cloudflare, Security, WAF): one rate-limiting rule for
   `POST` requests to `/api/evidence_pack` and `/api/intersect`, for example 10 requests per
   minute per IP, action Block.

## Check after deploy

| Check | Expected |
|---|---|
| `https://vhagar.lillieearthintelligence.com/` | Redirects to `/console` |
| `/console` | Region "US South", events with "live" in the count, map loads |
| Open an event | Tabs Overview and Evidence only; tier chip "Observed" |
| `/api/health` | `"status":"ok"`, `"mode":"live"`, `data_age_hours` under about 1 |
| `/docs` and `/api/debug/weather` | 404 |
| `/evidence` | Evidence Pack page |

## Updating

- Code: commit in VHAGAR, then `git push origin main` (GitHub) and `git push prod main` (VPS).
- Data: nothing to do. The container re-pulls the live snapshot every 10 minutes.
- Product page: edit `landing/us/vhagar.html` in PipelineWatch_NG and push `origin main`.

## Rollback

- Console: `cd ~/vhagar/deploy/vps && docker compose down` stops it; the product page link
  then fails, so also remove or revert the page. Or push the previous commit to `prod`.
- Tunnel: remove the `vhagar` ingress rule and restart `cloudflared`.

## Verified on 7 December 2026 (Claude sandbox, Python 3.13)

- 21 serving tests pass (`test_serve_public.py`, `test_serve_freshness.py`,
  `test_serve_candidates.py`, `test_serve_danger.py`); ruff clean; console script parses.
- The image contents (src, serve, console, evidence page, brand) with only the Dockerfile's
  packages served the live snapshot in public mode: US South showed 31 live events; public
  routes 200, hidden routes 404, root 302.
- Browser check: public console opens on US South with 31 events, tabs Overview and Evidence,
  tier "Observed", danger strip shows FWI only; internal mode unchanged.
- Not verified: the Docker image build itself (Docker Hub is not reachable from the sandbox)
  and anything on the VPS or Cloudflare.
