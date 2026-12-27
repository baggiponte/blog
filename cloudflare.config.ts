import { bindings, defineConfig } from "cf/config";

export default defineConfig({
  accountId: "3dd4d1b3677089482ceefbf6c3c06e1f",
  worker: {
    name: "blog",
    entrypoint: "./src/worker/index.ts",
    compatibilityDate: "2026-10-24",
    domains: ["baggianate.com", "www.baggianate.com", "baggiponte.com", "www.baggiponte.com"],
    workersDev: false,
    previewUrls: false,
    assets: {
      htmlHandling: "auto-trailing-slash",
      notFoundHandling: "404-page",
      runWorkerFirst: ["/api/*"],
    },
    env: {
      WORKOUT_RATE_LIMIT: bindings.rateLimit({
        namespace: "1001",
        simple: { limit: 30, period: 60 },
      }),
    },
  },
});
