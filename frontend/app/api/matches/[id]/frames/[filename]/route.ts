import { readFile } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";
import { getFrameAssetPath, isValidMatchId } from "@/lib/match-data";
import type { FrameView } from "@/lib/types";

type RouteContext = { params: Promise<{ id: string; filename: string }> };

export async function GET(request: Request, { params }: RouteContext) {
  const { id, filename } = await params;
  if (!isValidMatchId(id) || !/^frame_\d{5}\.jpg$/.test(filename)) {
    return NextResponse.json({ error: "مسار الصورة غير صالح" }, { status: 400 });
  }

  const requestedView = new URL(request.url).searchParams.get("view");
  let view: FrameView | "annotated";
  if (requestedView === null || requestedView === "original") {
    view = "original";
  } else if (
    requestedView === "detection" ||
    requestedView === "tracking" ||
    requestedView === "team" ||
    requestedView === "annotated"
  ) {
    view = requestedView;
  } else {
    return NextResponse.json({ error: "نوع الصورة غير صالح" }, { status: 400 });
  }
  const outputDirectory = process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : path.resolve(process.cwd(), "..", "outputs");

  try {
    let image: Buffer;
    try {
      image = await readFile(getFrameAssetPath(outputDirectory, id, filename, view));
    } catch (error) {
      if (
        view !== "annotated" ||
        !(error instanceof Error && "code" in error && error.code === "ENOENT")
      ) {
        throw error;
      }
      image = await readFile(path.join(outputDirectory, "detect", id, filename));
    }
    return new Response(new Uint8Array(image), {
      headers: {
        "Content-Type": "image/jpeg",
        "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
      },
    });
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      return NextResponse.json({ error: "صورة الفريم غير موجودة" }, { status: 404 });
    }
    console.error(`Failed to load ${view} frame ${filename} for ${id}`, error);
    return NextResponse.json({ error: "تعذّر قراءة صورة الفريم" }, { status: 500 });
  }
}
