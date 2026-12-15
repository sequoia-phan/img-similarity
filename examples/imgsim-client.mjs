// Minimal JavaScript client for the img-similarity HTTP API.
// Works in browsers and in Node.js 18+ (both have fetch, FormData and Blob built in).
//
//   import { ImgSimClient } from "./imgsim-client.mjs";
//   const api = new ImgSimClient("http://127.0.0.1:8000");
//   const result = await api.analyze(fileOrBlob, { query: "green capsules" });
//
// Full reference: docs/API.md, or /docs on the running server.

export class ImgSimError extends Error {
  constructor(status, message) {
    super(`${status}: ${message}`);
    this.status = status;          // HTTP status: 400 bad input, 404 unknown image_id, 413 too large
  }
}

export class ImgSimClient {
  constructor(baseUrl = "http://127.0.0.1:8000", { timeoutMs = 300_000 } = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;    // analysing can take minutes on a slow CPU
  }

  async #request(method, path, body) {
    const init = { method, signal: AbortSignal.timeout(this.timeoutMs) };
    if (body instanceof FormData) {
      init.body = body;            // fetch sets the multipart Content-Type with its boundary
    } else if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { "Content-Type": "application/json" };
    }
    const res = await fetch(this.baseUrl + path, init);
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch { data = { error: text }; }
    if (!res.ok) throw new ImgSimError(res.status, data.error ?? res.statusText);
    return data;
  }

  /** GET /api/health: { status, model, device, dtype, ... } */
  health() {
    return this.#request("GET", "/api/health");
  }

  /**
   * POST /api/find: image + text request in, positions of the matching objects out.
   * Returns { answer: { total, numbers }, objects: [{ number, position, box: [x, y, w, h], center: [x, y], ... }], ... }
   */
  find(image, query, { filename = "image.png", lang = "auto" } = {}) {
    const form = new FormData();
    form.append("file", image, image.name ?? filename);
    form.append("query", query);
    form.append("lang", lang);
    return this.#request("POST", "/api/find", form);
  }

  /**
   * POST /api/analyze: cut the image into objects, embed and group them.
   * image: a File / Blob (e.g. from <input type="file">, or fs.openAsBlob in Node).
   * options.images=false skips the base64 PNGs (much smaller response).
   */
  analyze(image, { filename = "image.png", query, lang = "auto", threshold, images = true } = {}) {
    const form = new FormData();
    form.append("file", image, image.name ?? filename);
    if (query) form.append("query", query);
    if (lang) form.append("lang", lang);
    if (threshold !== undefined) form.append("threshold", String(threshold));
    form.append("images", String(images));
    return this.#request("POST", "/api/analyze", form);
  }

  /** POST /api/query: select objects by a text request (fast, about 15 ms). */
  query(imageId, text, lang = "auto") {
    return this.#request("POST", "/api/query", { image_id: imageId, text, lang });
  }

  /** POST /api/classify: sort objects into labels, e.g. "pill, plant\nround: ball or ring". */
  classify(imageId, labels, lang = "auto") {
    return this.#request("POST", "/api/classify", { image_id: imageId, labels, lang });
  }

  /** DELETE /api/image/{id}: drop the server's cached data for an image. */
  forget(imageId) {
    return this.#request("DELETE", `/api/image/${encodeURIComponent(imageId)}`);
  }

  /**
   * Like query(), but re-analyses the image if the server no longer has it
   * (404: restarted, or pushed out of its 16-image cache).
   */
  async queryOrAnalyze(image, imageId, text, lang = "auto") {
    try {
      return { imageId, result: await this.query(imageId, text, lang) };
    } catch (e) {
      if (!(e instanceof ImgSimError) || e.status !== 404) throw e;
      const analysed = await this.analyze(image, { query: text, lang, images: false });
      return { imageId: analysed.image_id, result: analysed.query_result };
    }
  }
}

// Demo when run directly in Node:
//   node examples/imgsim-client.mjs sample7.png "tất cả viên thuốc" [http://127.0.0.1:8000]
const isMain = typeof process !== "undefined" && process.argv?.[1] &&
  import.meta.url === (await import("node:url")).pathToFileURL(process.argv[1]).href;
if (isMain) {
  const { openAsBlob } = await import("node:fs");
  const [file = "sample7.png", text = "tất cả viên thuốc", base] = process.argv.slice(2);
  const api = new ImgSimClient(base);

  const health = await api.health();
  console.log(`server: ${health.model} on ${health.device} (${health.dtype})`);

  const blob = await openAsBlob(file, { type: "image/png" });
  const found = await api.find(blob, text, { filename: file });
  console.log(`find "${text}":`, found.objects.map((o) => ({ number: o.number, box: o.box, center: o.center })));

  const analysed = await api.analyze(blob, { filename: file, query: text, images: false });
  console.log(`grid ${analysed.grid.join("x")}, ${analysed.objects.length} objects, ` +
              `${analysed.timing_ms.segment + analysed.timing_ms.embed} ms`);
  console.log(`"${text}" -> #${analysed.query_result.match_numbers.join(", #") || "(none)"}`);
  for (const o of analysed.objects.filter((o) => analysed.query_result.matches.includes(o.name))) {
    console.log(`  #${o.number}  ${o.position}  box=${o.box}`);
  }

  const classes = await api.classify(analysed.image_id, "pill, plant\nround things: ball or ring");
  console.log("classes:", classes.class_numbers, "unclassified:", classes.unclassified_numbers);

  console.log("forget:", await api.forget(analysed.image_id));
  try {
    await api.query(analysed.image_id, "pill");
  } catch (e) {
    console.log("query after forget:", e.message);   // 404: unknown or expired image_id …
  }
  const again = await api.queryOrAnalyze(blob, analysed.image_id, "pill");
  console.log(`queryOrAnalyze re-analysed: "pill" -> #${again.result.match_numbers.join(", #")}`);
}
