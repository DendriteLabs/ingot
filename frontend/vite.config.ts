import https from "node:https";
import { defineConfig, loadEnv, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), ["INGOT_", "VITE_"]);
  // the validator's feed; in dev and preview the live site stands in for it
  const feed = env.INGOT_FEED_URL || "https://theingot.ai";
  // kept-alive connections to the feed instead of a new one per request, and room for a slow connect: Node gives
  // each address of the host 250 ms by default, and a burst of requests that all miss it comes back as a 500 from
  // the proxy. No cap on the connections: a request the browser gave up on can hold its own a while, and a capped
  // pool then starves the next ones
  const agent = new https.Agent({ keepAlive: true, timeout: 20_000, autoSelectFamilyAttemptTimeout: 3000 } as https.AgentOptions);
  const upstream: ProxyOptions = { target: feed, changeOrigin: true, secure: true, agent, timeout: 20_000, proxyTimeout: 20_000 };
  const proxy = { "/api": upstream, "/data": upstream, "/llms.txt": upstream };

  return {
    plugins: [react()],
    server: {
      host: "0.0.0.0",
      port: 5174,
      strictPort: true,
      // a container on macOS does not always pass file events through
      watch: env.VITE_USE_POLLING === "true" ? { usePolling: true, interval: 250 } : undefined,
      proxy,
    },
    preview: { host: "0.0.0.0", port: 4174, proxy },
    build: {
      target: "es2022",
      rollupOptions: { output: { manualChunks: { react: ["react", "react-dom"], uplot: ["uplot"] } } },
    },
  };
});
