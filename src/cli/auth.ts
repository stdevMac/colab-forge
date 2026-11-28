const LOOPBACK_HOSTNAMES = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);

/**
 * Returns true if the given HTTP(S) base URL targets a local loopback host.
 */
export function isLoopbackBaseUrl(baseUrl: string): boolean {
  try {
    const parsed = new URL(baseUrl);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return false;
    }
    return LOOPBACK_HOSTNAMES.has(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

/**
 * Returns an Authorization Bearer header when COLAB_FORGE_AUTH_TOKEN is set.
 * If `targetBaseUrl` is supplied, only attaches the token when the target is loopback
 * so the local daemon token is never leaked to a remote host.
 */
export function getDaemonAuthHeaders(targetBaseUrl?: string): Record<string, string> {
  if (targetBaseUrl !== undefined && !isLoopbackBaseUrl(targetBaseUrl)) {
    return {};
  }
  const token = process.env.COLAB_FORGE_AUTH_TOKEN?.trim();
  if (!token) {
    return {};
  }
  return { Authorization: `Bearer ${token}` };
}
