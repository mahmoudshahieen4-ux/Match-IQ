import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { NextResponse } from "next/server";
import { isValidMatchId } from "@/lib/match-data";

type RouteContext = { params: Promise<{ id: string }> };

export async function GET(request: Request, { params }: RouteContext) {
  const { id } = await params;
  if (!isValidMatchId(id)) {
    return NextResponse.json({ error: "معرّف المباراة غير صالح" }, { status: 400 });
  }

  const outputDirectory = process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : path.resolve(process.cwd(), "..", "outputs");
  const videoPath = path.join(
    outputDirectory,
    "team_classification",
    "visualization",
    id,
    "team_classified.mp4",
  );

  try {
    const { size } = await stat(videoPath);
    const range = request.headers.get("range");
    let start = 0;
    let end = Math.max(size - 1, 0);
    let status = 200;

    if (range !== null) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (!match || size === 0 || (!match[1] && !match[2])) {
        return new Response(null, {
          status: 416,
          headers: { "Content-Range": `bytes */${size}` },
        });
      }

      if (!match[1]) {
        const suffixLength = Number(match[2]);
        if (!Number.isSafeInteger(suffixLength) || suffixLength <= 0) {
          return new Response(null, {
            status: 416,
            headers: { "Content-Range": `bytes */${size}` },
          });
        }
        start = Math.max(size - suffixLength, 0);
      } else {
        start = Number(match[1]);
        if (match[2]) end = Number(match[2]);
      }
      if (
        !Number.isSafeInteger(start) ||
        !Number.isSafeInteger(end) ||
        start < 0 ||
        start >= size ||
        end < start
      ) {
        return new Response(null, {
          status: 416,
          headers: { "Content-Range": `bytes */${size}` },
        });
      }
      end = Math.min(end, size - 1);
      status = 206;
    }

    const body = Readable.toWeb(createReadStream(videoPath, { start, end })) as ReadableStream<Uint8Array>;
    const headers: Record<string, string> = {
      "Content-Type": "video/mp4",
      "Accept-Ranges": "bytes",
      "Content-Length": String(end - start + 1),
      "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
    };
    if (status === 206) {
      headers["Content-Range"] = `bytes ${start}-${end}/${size}`;
    }
    return new Response(body, {
      status,
      headers: {
        ...headers,
      },
    });
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      return NextResponse.json({ error: "الفيديو المشروح غير موجود" }, { status: 404 });
    }
    console.error(`Failed to load video for ${id}`, error);
    return NextResponse.json({ error: "تعذّر قراءة الفيديو المشروح" }, { status: 500 });
  }
}
