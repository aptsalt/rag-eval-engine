/** @type {import('next').NextConfig} */
const nextConfig = {
  output: 'standalone',
  // Pin the dashboard as the project root for builds.
  turbopack: { root: __dirname },
}

module.exports = nextConfig
