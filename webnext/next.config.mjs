/** @type {import('next').NextConfig} */

// `npm run export` sets NEXT_OUTPUT=export to emit a fully static build into webnext/out,
// which server/app.py mounts at "/" so the whole app can be served by one process.
// The default (unset) build stays a normal Next server, for `npm run dev` / `next start`.
const isExport = process.env.NEXT_OUTPUT === "export";

const nextConfig = {
  reactStrictMode: false,
  ...(isExport ? { output: "export", images: { unoptimized: true } } : {}),
};

export default nextConfig;
