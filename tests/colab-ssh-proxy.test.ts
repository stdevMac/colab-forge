import http from "node:http";
import type { AddressInfo } from "node:net";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it } from "vitest";
import {
  HandshakeHttpError,
  WS_OPCODE,
  WsFrameDecoder,
  bridgeWebSocketStdio,
  buildColabSshWsUrl,
  computeWebSocketAccept,
  connectColabSshWebSocket,
  encodeWsFrame,
  isHostInNoProxy,
  resolveHttpProxyUrl,
  sessionNeedsTokenRefresh,
} from "../src/providers/colab-ssh-proxy.js";

const serversToClose: http.Server[] = [];

afterEach(async () => {
  await Promise.all(
    serversToClose.splice(0).map(
      (srv) =>
        new Promise<void>((resolve) => {
          srv.closeAllConnections?.();
          srv.close(() => resolve());
        }),
    ),
  );
});

describe("colab-ssh-proxy RFC 6455 wire contract", () => {
  it("connects to /colab/ssh WITHOUT an Origin header and bridges binary frames + ping/pong", async () => {
    let capturedUrl = "";
    let capturedHeaders: http.IncomingHttpHeaders = {};
    const serverReceived: Buffer[] = [];

    const server = http.createServer();
    serversToClose.push(server);

    server.on("upgrade", (req, socket) => {
      capturedUrl = req.url ?? "";
      capturedHeaders = req.headers;

      const key = req.headers["sec-websocket-key"];
      if (typeof key !== "string" || "origin" in req.headers) {
        socket.write(
          'HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 23\r\n\r\n{"message":"Forbidden"}',
        );
        socket.destroy();
        return;
      }

      const accept = computeWebSocketAccept(key);
      socket.write(
        [
          "HTTP/1.1 101 Switching Protocols",
          "Upgrade: websocket",
          "Connection: Upgrade",
          `Sec-WebSocket-Accept: ${accept}`,
          "",
          "",
        ].join("\r\n"),
      );

      // Immediately send a PING followed by a server banner frame (unmasked, per RFC 6455)
      socket.write(encodeWsFrame(WS_OPCODE.PING, Buffer.from("hb"), false));
      socket.write(encodeWsFrame(WS_OPCODE.BINARY, Buffer.from("SSH-2.0-OpenSSH_9.9\r\n"), false));

      const decoder = new WsFrameDecoder();
      let gotPong = false;
      socket.on("data", (chunk: Buffer) => {
        for (const frame of decoder.push(chunk)) {
          if (frame.opcode === WS_OPCODE.PONG && frame.payload.toString("utf8") === "hb") {
            gotPong = true;
          } else if (frame.opcode === WS_OPCODE.BINARY) {
            serverReceived.push(frame.payload);
            // Echo back once we have received client payload and PONG
            if (gotPong) {
              socket.write(encodeWsFrame(WS_OPCODE.BINARY, Buffer.from("ACK:"), false));
              socket.write(encodeWsFrame(WS_OPCODE.BINARY, frame.payload, false));
              socket.write(encodeWsFrame(WS_OPCODE.CLOSE, Buffer.alloc(0), false));
              socket.end();
            }
          }
        }
      });
    });

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;

    const wsUrl = buildColabSshWsUrl(`http://127.0.0.1:${port}`, "tok_abc123", "proxy");
    const pubkey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey colab-forge";
    const connected = await connectColabSshWebSocket({ wsUrl, pubkey, env: {} });

    expect(capturedHeaders.origin).toBeUndefined();
    expect(capturedHeaders["sec-fetch-mode"]).toBeUndefined();
    expect(capturedHeaders["x-colab-ssh-pubkey"]).toBe(pubkey);
    expect(capturedHeaders["x-colab-client-agent"]).toBe("colab-cli");
    expect(capturedUrl).toContain("/colab/ssh?");
    expect(capturedUrl).toContain("colab-runtime-proxy-token=tok_abc123");
    expect(capturedUrl).toContain("colab-client-agent=ssh-mode-proxy");

    const stdin = new PassThrough();
    const stdout = new PassThrough();
    const outChunks: Buffer[] = [];
    stdout.on("data", (c: Buffer) => outChunks.push(c));

    const bridgePromise = bridgeWebSocketStdio(connected.socket, connected.head, stdin, stdout);
    const largePayload = Buffer.alloc(300, 0x41); // exercises 16-bit extended length
    stdin.write(largePayload);

    const exitCode = await bridgePromise;
    expect(exitCode).toBe(0);

    const combinedOut = Buffer.concat(outChunks);
    expect(combinedOut.toString("utf8")).toContain("SSH-2.0-OpenSSH_9.9\r\n");
    expect(combinedOut.toString("utf8")).toContain(`ACK:${"A".repeat(300)}`);
    expect(Buffer.concat(serverReceived)).toEqual(largePayload);
  });

  it("surfaces exact HTTP 403 status and response body on handshake rejection", async () => {
    const server = http.createServer((_req, res) => {
      res.writeHead(403, { "Content-Type": "application/json" });
      res.end('{"message":"Forbidden"}');
    });
    serversToClose.push(server);

    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;

    const wsUrl = buildColabSshWsUrl(`http://127.0.0.1:${port}`, "tok_bad");
    await expect(
      connectColabSshWebSocket({ wsUrl, pubkey: "ssh-ed25519 AAAA test", env: {} }),
    ).rejects.toMatchObject({
      name: "HandshakeHttpError",
      statusCode: 403,
      fromHttpProxy: false,
      body: '{"message":"Forbidden"}',
    });
  });

  it("reports HTTP proxy CONNECT 403 rejection distinctly as fromHttpProxy", async () => {
    const proxyServer = http.createServer();
    serversToClose.push(proxyServer);

    proxyServer.on("connect", (_req, clientSocket) => {
      clientSocket.write(
        "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n\r\nWebSocket upgrades are not allowed",
      );
      clientSocket.end();
    });

    await new Promise<void>((resolve) => proxyServer.listen(0, "127.0.0.1", () => resolve()));
    const { port } = proxyServer.address() as AddressInfo;

    const wsUrl = "wss://8080-gpu-l4-test.prod.r.colab.dev/colab/ssh?colab-runtime-proxy-token=t";
    let caught: unknown;
    try {
      await connectColabSshWebSocket({
        wsUrl,
        pubkey: "ssh-ed25519 AAAA test",
        env: { HTTPS_PROXY: `http://127.0.0.1:${port}` },
      });
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(HandshakeHttpError);
    expect((caught as HandshakeHttpError).statusCode).toBe(403);
    expect((caught as HandshakeHttpError).fromHttpProxy).toBe(true);
    expect((caught as Error).message).toContain("[colab-proxy] HTTP proxy rejected CONNECT");
  });

  it("handles fragmented TCP chunks and multi-size frames in WsFrameDecoder", () => {
    const decoder = new WsFrameDecoder();
    const f1 = encodeWsFrame(WS_OPCODE.BINARY, Buffer.from("hello"), true);
    const f2 = encodeWsFrame(WS_OPCODE.BINARY, Buffer.alloc(70_000, 0x42), false);
    const combined = Buffer.concat([f1, f2]);

    const out: Buffer[] = [];
    // Push byte-by-byte for the first frame + part of the second, then rest in chunks
    for (let i = 0; i < f1.length + 12; i += 1) {
      for (const frame of decoder.push(combined.subarray(i, i + 1))) {
        out.push(frame.payload);
      }
    }
    for (const frame of decoder.push(combined.subarray(f1.length + 12))) {
      out.push(frame.payload);
    }

    expect(out).toHaveLength(2);
    expect(out[0]?.toString("utf8")).toBe("hello");
    expect(out[1]?.length).toBe(70_000);
    expect(out[1]?.every((b) => b === 0x42)).toBe(true);
  });

  it("evaluates NO_PROXY and token refresh margins accurately", () => {
    expect(isHostInNoProxy("127.0.0.1", "localhost,127.0.0.1")).toBe(true);
    expect(isHostInNoProxy("a.prod.r.colab.dev", ".colab.dev")).toBe(true);
    expect(isHostInNoProxy("a.prod.r.colab.dev", "example.com")).toBe(false);

    const target = new URL("wss://runtime.prod.r.colab.dev/colab/ssh");
    expect(
      resolveHttpProxyUrl(target, { HTTPS_PROXY: "http://127.0.0.1:8888", NO_PROXY: ".colab.dev" }),
    ).toBeNull();
    expect(resolveHttpProxyUrl(target, { HTTPS_PROXY: "http://127.0.0.1:8888" })?.href).toBe(
      "http://127.0.0.1:8888/",
    );

    const now = Date.parse("2026-12-04T20:00:00Z");
    expect(
      sessionNeedsTokenRefresh(
        { token: "t", url: "https://x", token_expires_at: "2026-12-04T20:30:00Z" },
        now,
      ),
    ).toBe(false);
    expect(
      sessionNeedsTokenRefresh(
        { token: "t", url: "https://x", token_expires_at: "2026-12-04T20:03:00Z" },
        now,
      ),
    ).toBe(true);
    expect(sessionNeedsTokenRefresh({ token: "t", url: "https://x" }, now)).toBe(true);
  });
});
