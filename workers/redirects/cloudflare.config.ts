import { defineConfig } from "cf/config";

// The old subdomains' redirects to baggiponte.com, in one Worker (src/index.ts). It replaces the `talks` and `tools`
// Workers: detach their custom domains, or delete them, before the first deploy.
export default defineConfig({
  accountId: "3dd4d1b3677089482ceefbf6c3c06e1f",
  worker: {
    name: "redirects",
    compatibilityDate: "2026-10-24",
    entrypoint: "./src/index.ts",
    domains: ["talks.baggiponte.com", "tools.baggiponte.com"],
    workersDev: false,
    previewUrls: false,
  },
});
