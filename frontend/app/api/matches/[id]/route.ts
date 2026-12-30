import { NextResponse } from "next/server";
import { buildMatchSummary, isValidMatchId, readMatchData } from "@/lib/match-data";

type RouteContext = { params: Promise<{ id: string }> };

export async function GET(request: Request, { params }: RouteContext) {
  const { id } = await params;
  if (!isValidMatchId(id)) {
    return NextResponse.json({ error: "معرّف المباراة غير صالح" }, { status: 400 });
  }

  try {
    const data = await readMatchData(id);
    const frames = data.frames;
    if (frames.length === 0) {
      return NextResponse.json({ error: "لا توجد فريمات لهذه المباراة" }, { status: 404 });
    }

    const frameParameter = new URL(request.url).searchParams.get("frame");
    const requestedIndex = frameParameter === null ? 0 : Number(frameParameter);
    if (!Number.isInteger(requestedIndex) || requestedIndex < 0 || requestedIndex >= frames.length) {
      return NextResponse.json({ error: "رقم الفريم المطلوب غير صالح" }, { status: 400 });
    }
    const frameIndex = requestedIndex;

    return NextResponse.json({
      summary: buildMatchSummary(id, data),
      frame: frames[frameIndex],
      frameIndex,
    });
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      return NextResponse.json({ error: "ملف بيانات المباراة غير موجود" }, { status: 404 });
    }
    console.error(`Failed to load ${id} detections`, error);
    return NextResponse.json({ error: "تعذّر قراءة بيانات المباراة" }, { status: 500 });
  }
}
