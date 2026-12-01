# orbit-api

Backend for Orbit, a project tracker for small teams. Billing runs on Stripe
(webhooks in `src/billing/`), auth is cookie sessions (`src/auth/`).

TraceBack's demo agent works on a fresh copy of this folder every run
(`demo/.work/orbit`); this copy is the untouched baseline.

    npm test
