#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import tls from "node:tls";
import { fileURLToPath } from "node:url";

const WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const SSH_PATH = "/colab/ssh";
const PUBKEY_HEADER = "X-Colab-Ssh-Pubkey";
const CLIENT_AGENT_HEADER = "X-Colab-Client-Agent";
const CLIENT_AGENT_VALUE = "colab-cli";
const DEFAULT_SSH_MODE = "proxy";
const TOKEN_REFRESH_MARGIN_MS = 5 * 60 * 1000;
const MAX_WS_FRAME_PAYLOAD = 64 * 1024;
const MAX_INCOMING_FRAME_BYTES = 64 * 1024 * 1024;
const HANDSHAKE_TIMEOUT_MS = 30_000;

export const WS_OPCODE = {
  CONTINUATION: 0x0,
  TEXT: 0x1,
  BINARY: 0x2,
  CLOSE: 0x8,
  PING: 0x9,
  PONG: 0xa,
} as const;

export interface ColabSessionRecord {
  name?: string;
  token?: string;
  url?: string;
  endpoint?: string;
  token_expires_at?: string | null;
}

export interface DecodedWsFrame {
  fin: boolean;
  opcode: number;
  payload: Buffer;
}

export class HandshakeHttpError extends Error {
  readonly statusCode: number | undefined;
  readonly body: string;
  readonly fromHttpProxy: boolean;

  constructor(
    message: string,
    opts: { statusCode?: number; body?: string; fromHttpProxy?: boolean } = {},
  ) {
    super(message);
    this.name = "HandshakeHttpError";
    this.statusCode = opts.statusCode;
    this.body = opts.body ?? "";
    this.fromHttpProxy = opts.fromHttpProxy ?? false;
  }
}

export function computeWebSocketAccept(key: string): string {
  return createHash("sha1").update(`${key}${WS_GUID}`).digest("base64");
}

export function encodeWsFrame(opcode: number, payload: Buffer, mask = true): Buffer {
  const len = payload.length;
  let headerLen = 2;
  if (len >= 126 && len <= 0xffff) {
    headerLen += 2;
  } else if (len > 0xffff) {
    headerLen += 8;
  }
  const maskLen = mask ? 4 : 0;
  const frame = Buffer.allocUnsafe(headerLen + maskLen + len);
  frame[0] = 0x80 | (opcode & 0x0f);

  const maskBit = mask ? 0x80 : 0x00;
  let offset = 2;
  if (len < 126) {
    frame[1] = maskBit | len;
  } else if (len <= 0xffff) {
    frame[1] = maskBit | 126;
    frame.writeUInt16BE(len, 2);
    offset = 4;
  } else {
    frame[1] = maskBit | 127;
    frame.writeBigUInt64BE(BigInt(len), 2);
    offset = 10;
  }

  if (mask) {
    const maskKey = randomBytes(4);
    maskKey.copy(frame, offset);
    offset += 4;
    for (let i = 0; i < len; i += 1) {
      frame[offset + i] = payload[i]! ^ maskKey[i & 3]!;
    }
  } else if (len > 0) {
    payload.copy(frame, offset);
  }

  return frame;
}

export class WsFrameDecoder {
  private buffer: Buffer = Buffer.alloc(0);

  push(chunk: Buffer): DecodedWsFrame[] {
    if (chunk.length === 0) return [];
    this.buffer =
      this.buffer.length === 0 ? Buffer.from(chunk) : Buffer.concat([this.buffer, chunk]);
    const frames: DecodedWsFrame[] = [];

    while (this.buffer.length >= 2) {
      const b0 = this.buffer[0]!;
      const b1 = this.buffer[1]!;
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let payloadLen = b1 & 0x7f;
      let offset = 2;

      if (payloadLen === 126) {
        if (this.buffer.length < 4) break;
        payloadLen = this.buffer.readUInt16BE(2);
        offset = 4;
      } else if (payloadLen === 127) {
        if (this.buffer.length < 10) break;
        const bigLen = this.buffer.readBigUInt64BE(2);
        if (bigLen > BigInt(MAX_INCOMING_FRAME_BYTES)) {
          throw new Error(`WebSocket frame payload exceeds limit (${bigLen.toString()} bytes)`);
        }
        payloadLen = Number(bigLen);
        offset = 10;
      }

      if (payloadLen > MAX_INCOMING_FRAME_BYTES) {
        throw new Error(`WebSocket frame payload exceeds limit (${payloadLen} bytes)`);
      }

      const maskBytes = masked ? 4 : 0;
      const totalLen = offset + maskBytes + payloadLen;
      if (this.buffer.length < totalLen) break;

      let payload: Buffer;
      if (masked) {
        const maskKey = this.buffer.subarray(offset, offset + 4);
        const raw = this.buffer.subarray(offset + 4, totalLen);
        payload = Buffer.allocUnsafe(payloadLen);
        for (let i = 0; i < payloadLen; i += 1) {
          payload[i] = raw[i]! ^ maskKey[i & 3]!;
        }
      } else {
        payload = Buffer.from(this.buffer.subarray(offset, totalLen));
      }

      this.buffer =
        totalLen === this.buffer.length
          ? Buffer.alloc(0)
          : Buffer.from(this.buffer.subarray(totalLen));
      frames.push({ fin, opcode, payload });
    }

    return frames;
  }
}

export function buildColabSshWsUrl(
  sessionUrl: string,
  token: string,
  mode = DEFAULT_SSH_MODE,
): string {
  const parsed = new URL(sessionUrl);
  const scheme = parsed.protocol === "https:" ? "wss:" : "ws:";
  return (
    `${scheme}//${parsed.host}${SSH_PATH}` +
    `?colab-runtime-proxy-token=${encodeURIComponent(token)}` +
    `&colab-client-agent=${encodeURIComponent(CLIENT_AGENT_VALUE)}` +
    `&colab-client-agent=${encodeURIComponent(`ssh-mode-${mode}`)}`
  );
}

export function isHostInNoProxy(hostname: string, noProxyEnv?: string): boolean {
  if (!noProxyEnv) return false;
  const host = hostname.toLowerCase();
  const entries = noProxyEnv
    .split(",")
    .map((e) => e.trim().toLowerCase())
    .filter(Boolean);

  for (const entry of entries) {
    if (entry === "*") return true;
    const clean = entry.replace(/:\d+$/, "");
    if (!clean) continue;
    if (clean.startsWith(".")) {
      if (host.endsWith(clean) || host === clean.slice(1)) return true;
    } else if (host === clean || host.endsWith(`.${clean}`)) {
      return true;
    }
  }
  return false;
}

export function resolveHttpProxyUrl(
  targetUrl: URL,
  env: Record<string, string | undefined> = process.env,
): URL | null {
  const noProxy = env.no_proxy ?? env.NO_PROXY;
  if (isHostInNoProxy(targetUrl.hostname, noProxy)) {
    return null;
  }
  const isSecure = targetUrl.protocol === "wss:" || targetUrl.protocol === "https:";
  const raw = isSecure ? (env.https_proxy ?? env.HTTPS_PROXY) : (env.http_proxy ?? env.HTTP_PROXY);
  if (!raw || !raw.trim()) return null;
  try {
    return new URL(raw.trim());
  } catch {
    return null;
  }
}

export function expandHome(filePath: string): string {
  if (filePath === "~") return os.homedir();
  if (filePath.startsWith("~/") || filePath.startsWith("~\\")) {
    return path.join(os.homedir(), filePath.slice(2));
  }
  return filePath;
}

export function resolvePubkey(identityPath?: string): string {
  if (identityPath) {
    const expanded = expandHome(identityPath);
    const pubPath = expanded.endsWith(".pub") ? expanded : `${expanded}.pub`;
    const privPath = expanded.endsWith(".pub") ? expanded.slice(0, -4) : expanded;

    if (existsSync(pubPath)) {
      const content = readFileSync(pubPath, "utf8").trim();
      if (content) return content;
    }

    const target = existsSync(privPath) ? privPath : expanded;
    if (!existsSync(target)) {
      throw new Error(`[colab] --identity ${target}: file not found.`);
    }
    const derived = execFileSync("ssh-keygen", ["-y", "-f", target], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
    if (!derived) {
      throw new Error(`[colab] ssh-keygen produced no key for ${target}.`);
    }
    return derived;
  }

  const sshDir = path.join(os.homedir(), ".ssh");
  for (const name of ["id_ed25519.pub", "id_ecdsa.pub"]) {
    const candidate = path.join(sshDir, name);
    if (existsSync(candidate)) {
      const content = readFileSync(candidate, "utf8").trim();
      if (content) return content;
    }
  }
  throw new Error(
    "[colab] no SSH public key found in ~/.ssh/. Run `ssh-keygen -t ed25519` or pass --identity.",
  );
}

export function readSessionFromConfig(
  configPath: string,
  sessionName: string,
): ColabSessionRecord | null {
  if (!existsSync(configPath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(configPath, "utf8")) as Record<
      string,
      ColabSessionRecord
    >;
    const rec = parsed?.[sessionName];
    if (!rec || typeof rec !== "object") return null;
    return rec;
  } catch {
    return null;
  }
}

export function sessionNeedsTokenRefresh(
  session: ColabSessionRecord | null,
  nowMs = Date.now(),
): boolean {
  if (!session || !session.token || !session.url) return true;
  if (!session.token_expires_at) return true;
  const expiresMs = Date.parse(session.token_expires_at);
  if (Number.isNaN(expiresMs)) return true;
  return expiresMs - nowMs <= TOKEN_REFRESH_MARGIN_MS;
}

function refreshSessionViaColabCli(
  colabBin: string,
  configPath: string,
  sessionName: string,
): void {
  try {
    execFileSync(colabBin, ["--config", configPath, "status", "-s", sessionName], {
      stdio: ["ignore", "ignore", "pipe"],
      timeout: 20_000,
    });
  } catch {
    // Best-effort refresh; callers will re-read sessions.json and surface any missing session error.
  }
}

function openHttpProxyTunnel(
  proxyUrl: URL,
  targetHost: string,
  targetPort: number,
  timeoutMs: number,
): Promise<net.Socket> {
  return new Promise<net.Socket>((resolve, reject) => {
    const proxyPort = proxyUrl.port
      ? Number.parseInt(proxyUrl.port, 10)
      : proxyUrl.protocol === "https:"
        ? 443
        : 80;
    const isProxyTls = proxyUrl.protocol === "https:";
    const socket: net.Socket = isProxyTls
      ? tls.connect({
          host: proxyUrl.hostname,
          port: proxyPort,
          servername: proxyUrl.hostname,
        })
      : net.connect({ host: proxyUrl.hostname, port: proxyPort });

    let settled = false;
    const finish = (err: Error | null, res?: net.Socket) => {
      if (settled) return;
      settled = true;
      socket.setTimeout(0);
      socket.removeAllListeners("data");
      socket.removeAllListeners("error");
      socket.removeAllListeners("timeout");
      socket.removeAllListeners("close");
      if (err) {
        socket.destroy();
        reject(err);
      } else {
        resolve(res!);
      }
    };

    socket.setTimeout(timeoutMs);
    socket.once("timeout", () => {
      finish(new Error(`HTTP proxy CONNECT timed out after ${timeoutMs}ms`));
    });
    socket.once("error", (err) => {
      finish(new Error(`HTTP proxy connection failed: ${err.message}`));
    });
    socket.once("close", () => {
      finish(new Error("HTTP proxy closed connection during CONNECT handshake"));
    });

    const authority = `${targetHost}:${targetPort}`;
    const lines = [
      `CONNECT ${authority} HTTP/1.1`,
      `Host: ${authority}`,
      "Proxy-Connection: Keep-Alive",
    ];
    if (proxyUrl.username || proxyUrl.password) {
      const auth = Buffer.from(
        `${decodeURIComponent(proxyUrl.username)}:${decodeURIComponent(proxyUrl.password)}`,
      ).toString("base64");
      lines.push(`Proxy-Authorization: Basic ${auth}`);
    }
    const connectReq = `${lines.join("\r\n")}\r\n\r\n`;

    const onConnect = () => {
      socket.write(connectReq);
    };
    if (isProxyTls) {
      socket.once("secureConnect", onConnect);
    } else {
      socket.once("connect", onConnect);
    }

    let rawHeader = Buffer.alloc(0);
    socket.on("data", (chunk: Buffer) => {
      rawHeader = Buffer.concat([rawHeader, chunk]);
      const headerEnd = rawHeader.indexOf("\r\n\r\n");
      if (headerEnd === -1) {
        if (rawHeader.length > 16 * 1024) {
          finish(new Error("HTTP proxy CONNECT response header too large"));
        }
        return;
      }

      const headerText = rawHeader.subarray(0, headerEnd).toString("utf8");
      const remainder = rawHeader.subarray(headerEnd + 4);
      const statusLine = headerText.split("\r\n")[0] ?? "";
      const match = statusLine.match(/^HTTP\/\d\.\d\s+(\d{3})\s*(.*)$/i);
      const statusCode = match ? Number.parseInt(match[1]!, 10) : 0;

      if (statusCode !== 200) {
        const bodySnippet = remainder.toString("utf8").trim().slice(0, 300);
        const reason = match?.[2]?.trim() || "Proxy Error";
        const detail = bodySnippet ? `${reason}: ${bodySnippet}` : reason;
        finish(
          new HandshakeHttpError(
            `[colab-proxy] HTTP proxy rejected CONNECT (HTTP ${statusCode || "unknown"}): ${detail}`,
            { statusCode: statusCode || undefined, body: bodySnippet, fromHttpProxy: true },
          ),
        );
        return;
      }

      if (remainder.length > 0) {
        socket.unshift(remainder);
      }
      finish(null, socket);
    });
  });
}

export function formatHandshakeError(
  statusCode: number | undefined,
  body: string,
  fromHttpProxy = false,
): string {
  const snippet = body.replace(/\s+/g, " ").trim().slice(0, 240);
  if (fromHttpProxy) {
    return `[colab-proxy] HTTP proxy rejected tunnel (HTTP ${statusCode ?? "unknown"})${snippet ? `: ${snippet}` : ""}`;
  }
  switch (statusCode) {
    case 400:
      return `[colab] Server rejected pubkey (HTTP 400)${snippet ? `: ${snippet}` : ""}`;
    case 401:
      return `[colab] Authentication failed (HTTP 401): the runtime-proxy token is invalid or expired.${snippet ? ` (${snippet})` : ""}`;
    case 403:
      return `[colab] Forbidden (HTTP 403): the runtime refused the /colab/ssh upgrade${snippet ? `: ${snippet}` : "."}`;
    case 404:
      return `[colab] Endpoint not found (HTTP 404): this runtime does not expose /colab/ssh.${snippet ? ` (${snippet})` : ""}`;
    case 429:
      return `[colab] Already-active SSH session or session limit reached (HTTP 429)${snippet ? `: ${snippet}` : "."}`;
    case 502:
      return `[colab] Bad gateway (HTTP 502): the runtime's local sshd is unreachable.${snippet ? ` (${snippet})` : ""}`;
    default:
      return `[colab] WebSocket upgrade rejected (HTTP ${statusCode ?? "unknown"})${snippet ? `: ${snippet}` : ""}`;
  }
}

export interface ConnectedWebSocket {
  socket: net.Socket;
  head: Buffer;
}

export interface ConnectWebSocketOptions {
  wsUrl: string;
  pubkey: string;
  timeoutMs?: number;
  env?: Record<string, string | undefined>;
}

/**
 * Opens an RFC 6455 WebSocket connection to Colab's `/colab/ssh` endpoint
 * WITHOUT sending an `Origin` header (which Google Colab's runtime rejects
 * with HTTP 403 since 2026-12-02).
 */
export async function connectColabSshWebSocket(
  opts: ConnectWebSocketOptions,
): Promise<ConnectedWebSocket> {
  const target = new URL(opts.wsUrl);
  const isSecure = target.protocol === "wss:" || target.protocol === "https:";
  const port = target.port ? Number.parseInt(target.port, 10) : isSecure ? 443 : 80;
  const timeoutMs = opts.timeoutMs ?? HANDSHAKE_TIMEOUT_MS;
  const proxyUrl = resolveHttpProxyUrl(target, opts.env);

  let tunnelSocket: net.Socket | null = null;
  if (proxyUrl) {
    const rawTunnel = await openHttpProxyTunnel(proxyUrl, target.hostname, port, timeoutMs);
    if (isSecure) {
      tunnelSocket = await new Promise<tls.TLSSocket>((resolve, reject) => {
        const tlsSock = tls.connect({
          socket: rawTunnel,
          servername: target.hostname,
        });
        const onError = (err: Error) => {
          tlsSock.destroy();
          reject(err);
        };
        tlsSock.once("error", onError);
        tlsSock.once("secureConnect", () => {
          tlsSock.removeListener("error", onError);
          resolve(tlsSock);
        });
      });
    } else {
      tunnelSocket = rawTunnel;
    }
  }

  const wsKey = randomBytes(16).toString("base64");
  const expectedAccept = computeWebSocketAccept(wsKey);

  // Deliberately omit `Origin` and `Sec-Fetch-*`: Colab's runtime proxy rejects
  // `/colab/ssh` upgrades that carry an Origin header with HTTP 403.
  const headers: Record<string, string> = {
    Host: target.host,
    Upgrade: "websocket",
    Connection: "Upgrade",
    "Sec-WebSocket-Key": wsKey,
    "Sec-WebSocket-Version": "13",
    [PUBKEY_HEADER]: opts.pubkey,
    [CLIENT_AGENT_HEADER]: CLIENT_AGENT_VALUE,
  };

  return new Promise<ConnectedWebSocket>((resolve, reject) => {
    let settled = false;
    const finish = (err: Error | null, result?: ConnectedWebSocket) => {
      if (settled) return;
      settled = true;
      if (err) {
        tunnelSocket?.destroy();
        reject(err);
      } else {
        resolve(result!);
      }
    };

    const requestPath = `${target.pathname}${target.search}`;
    const req = tunnelSocket
      ? http.request({
          host: target.hostname,
          port,
          path: requestPath,
          method: "GET",
          headers,
          agent: false,
          createConnection: () => tunnelSocket!,
        })
      : (isSecure ? https : http).request({
          host: target.hostname,
          port,
          path: requestPath,
          method: "GET",
          headers,
          agent: false,
        });

    req.setTimeout(timeoutMs, () => {
      req.destroy();
      finish(new Error(`[colab] WebSocket handshake timed out after ${timeoutMs}ms`));
    });

    req.on("error", (err) => {
      finish(
        new Error(
          `[colab] WebSocket connection failed: ${err.message}. Check your network and that the runtime is healthy.`,
        ),
      );
    });

    req.on("upgrade", (res, socket, head) => {
      req.setTimeout(0);
      const acceptHeader = res.headers["sec-websocket-accept"];
      const acceptValue = Array.isArray(acceptHeader) ? acceptHeader[0] : acceptHeader;
      if (acceptValue !== expectedAccept) {
        socket.destroy();
        finish(
          new Error(
            "[colab] Invalid Sec-WebSocket-Accept header during /colab/ssh upgrade handshake",
          ),
        );
        return;
      }
      finish(null, { socket, head });
    });

    req.on("response", (res) => {
      const chunks: Buffer[] = [];
      let total = 0;
      res.on("data", (chunk: Buffer) => {
        if (total < 4096) {
          chunks.push(chunk);
          total += chunk.length;
        }
      });
      res.on("end", () => {
        const body = Buffer.concat(chunks).toString("utf8");
        const statusCode = res.statusCode;
        const msg = formatHandshakeError(statusCode, body, false);
        finish(new HandshakeHttpError(msg, { statusCode, body, fromHttpProxy: false }));
      });
      res.on("error", (err) => {
        finish(new Error(`[colab] Failed reading handshake error response: ${err.message}`));
      });
    });

    req.end();
  });
}

export function bridgeWebSocketStdio(
  socket: net.Socket,
  head: Buffer,
  stdin: NodeJS.ReadableStream = process.stdin,
  stdout: NodeJS.WritableStream = process.stdout,
): Promise<number> {
  return new Promise<number>((resolve) => {
    const decoder = new WsFrameDecoder();
    let closed = false;
    let closeFrameSent = false;

    const sendClose = () => {
      if (closeFrameSent || socket.destroyed || !socket.writable) return;
      closeFrameSent = true;
      try {
        socket.write(encodeWsFrame(WS_OPCODE.CLOSE, Buffer.alloc(0), true));
      } catch {
        // Ignore write-after-close races.
      }
    };

    const shutdown = (code = 0) => {
      if (closed) return;
      closed = true;
      stdin.pause();
      stdin.removeAllListeners("data");
      stdin.removeAllListeners("end");
      stdin.removeAllListeners("error");
      socket.removeAllListeners("data");
      socket.removeAllListeners("close");
      socket.removeAllListeners("error");
      if (!socket.destroyed) {
        socket.end();
        socket.destroy();
      }
      resolve(code);
    };

    const handleFrames = (chunk: Buffer) => {
      if (closed || chunk.length === 0) return;
      let frames: DecodedWsFrame[];
      try {
        frames = decoder.push(chunk);
      } catch {
        sendClose();
        shutdown(1);
        return;
      }

      for (const frame of frames) {
        if (frame.opcode === WS_OPCODE.CLOSE) {
          sendClose();
          shutdown(0);
          return;
        }
        if (frame.opcode === WS_OPCODE.PING) {
          if (!socket.destroyed && socket.writable) {
            socket.write(encodeWsFrame(WS_OPCODE.PONG, frame.payload, true));
          }
          continue;
        }
        if (frame.opcode === WS_OPCODE.PONG) {
          continue;
        }
        if (
          frame.opcode === WS_OPCODE.BINARY ||
          frame.opcode === WS_OPCODE.TEXT ||
          frame.opcode === WS_OPCODE.CONTINUATION
        ) {
          if (frame.payload.length > 0) {
            const ok = stdout.write(frame.payload);
            if (!ok) {
              socket.pause();
              stdout.once("drain", () => {
                if (!closed && !socket.destroyed) {
                  socket.resume();
                }
              });
            }
          }
        }
      }
    };

    socket.setNoDelay(true);
    socket.on("data", handleFrames);
    socket.on("close", () => shutdown(0));
    socket.on("error", () => shutdown(0));
    stdout.on("error", () => {
      sendClose();
      shutdown(0);
    });

    stdin.on("data", (chunk: Buffer | string) => {
      if (closed || socket.destroyed || !socket.writable) return;
      const buf = typeof chunk === "string" ? Buffer.from(chunk, "utf8") : chunk;
      let offset = 0;
      while (offset < buf.length) {
        const end = Math.min(offset + MAX_WS_FRAME_PAYLOAD, buf.length);
        const slice = buf.subarray(offset, end);
        offset = end;
        const ok = socket.write(encodeWsFrame(WS_OPCODE.BINARY, slice, true));
        if (!ok) {
          stdin.pause();
          socket.once("drain", () => {
            if (!closed) stdin.resume();
          });
        }
      }
    });

    stdin.on("end", () => {
      sendClose();
      setTimeout(() => shutdown(0), 200).unref();
    });

    stdin.on("error", () => {
      sendClose();
      shutdown(0);
    });

    if (head.length > 0) {
      handleFrames(head);
    }

    if (!closed) {
      stdin.resume();
    }
  });
}

interface ParsedCliArgs {
  configPath: string;
  sessionName: string;
  identityPath?: string;
  colabBin: string;
  mode: string;
}

function parseCliArgs(argv: string[]): ParsedCliArgs {
  let configPath = path.join(os.homedir(), ".config", "colab-cli", "sessions.json");
  let sessionName = "";
  let identityPath: string | undefined;
  let colabBin = "colab";
  let mode = DEFAULT_SSH_MODE;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]!;
    if (arg === "--config" && argv[i + 1]) {
      configPath = argv[++i]!;
    } else if ((arg === "-s" || arg === "--session") && argv[i + 1]) {
      sessionName = argv[++i]!;
    } else if ((arg === "-i" || arg === "--identity") && argv[i + 1]) {
      identityPath = argv[++i]!;
    } else if (arg === "--colab-bin" && argv[i + 1]) {
      colabBin = argv[++i]!;
    } else if (arg === "--mode" && argv[i + 1]) {
      mode = argv[++i]!;
    } else if (arg === "--proxy-mode") {
      // Accepted for OpenSSH ProxyCommand parity with `colab ssh --proxy-mode`.
    }
  }

  if (!sessionName) {
    throw new Error("[colab] missing required -s / --session argument.");
  }

  return { configPath, sessionName, identityPath, colabBin, mode };
}

async function runProxyCli(argv: string[]): Promise<number> {
  const args = parseCliArgs(argv);
  const pubkey = resolvePubkey(args.identityPath);

  let session = readSessionFromConfig(args.configPath, args.sessionName);
  if (sessionNeedsTokenRefresh(session)) {
    refreshSessionViaColabCli(args.colabBin, args.configPath, args.sessionName);
    session = readSessionFromConfig(args.configPath, args.sessionName);
  }

  if (!session || !session.url || !session.token) {
    process.stderr.write(
      `[colab] session '${args.sessionName}' not found. Run \`colab sessions\` to list active sessions.\n`,
    );
    return 2;
  }

  let connected: ConnectedWebSocket;
  try {
    connected = await connectColabSshWebSocket({
      wsUrl: buildColabSshWsUrl(session.url, session.token, args.mode),
      pubkey,
    });
  } catch (err) {
    // If the cached token just expired (HTTP 401), refresh once via `colab status` and retry.
    if (err instanceof HandshakeHttpError && err.statusCode === 401 && !err.fromHttpProxy) {
      refreshSessionViaColabCli(args.colabBin, args.configPath, args.sessionName);
      const refreshed = readSessionFromConfig(args.configPath, args.sessionName);
      if (refreshed?.url && refreshed?.token) {
        connected = await connectColabSshWebSocket({
          wsUrl: buildColabSshWsUrl(refreshed.url, refreshed.token, args.mode),
          pubkey,
        });
      } else {
        throw err;
      }
    } else {
      throw err;
    }
  }

  const onSignal = () => {
    try {
      connected.socket.destroy();
    } catch {
      // Ignore.
    }
    process.exit(0);
  };
  for (const sig of ["SIGHUP", "SIGTERM", "SIGINT"] as const) {
    process.on(sig, onSignal);
  }

  return bridgeWebSocketStdio(connected.socket, connected.head);
}

function isMainModule(): boolean {
  if (!process.argv[1]) return false;
  try {
    return path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isMainModule()) {
  runProxyCli(process.argv.slice(2))
    .then((code) => {
      process.exit(code);
    })
    .catch((err: unknown) => {
      const message = err instanceof Error ? err.message : String(err);
      process.stderr.write(`${message}\n`);
      process.exit(1);
    });
}
