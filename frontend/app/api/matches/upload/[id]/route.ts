import { readFile } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";
import { isValidMatchId } from "@/lib/match-data";
import type { AnalysisJob } from "@/lib/types";

type RouteContext = { params: Promise<{ id: string }> };

function outputRoot(): string {
  return process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : process.env.MATCHIQ_PROJECT_ROOT
      ? path.join(path.resolve(process.env.MATCHIQ_PROJECT_ROOT), "outputs")
      : path.resolve(process.cwd(), "..", "outputs");
}

export async function GET(_request: Request, { params }: RouteContext) {
  const { id } = await params;
  if (!isValidMatchId(id) || !/^match_upload_[0-9a-f]{16}$/.test(id)) {
    return NextResponse.json({ error: "معرّف التحليل غير صالح" }, { status: 400 });
  }

  try {
    const jobPath = path.join(outputRoot(), "analysis_jobs", `${id}.json`);
    const job = JSON.parse(await readFile(jobPath, "utf8")) as AnalysisJob;
    if (job.id !== id) {
      throw new Error(`Analysis job ID mismatch: ${id}`);
    }
    return NextResponse.json({ job });
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      return NextResponse.json({ error: "طلب التحليل غير موجود" }, { status: 404 });
    }
    console.error(`Could not read MatchIQ analysis status ${id}`, error);
    return NextResponse.json({ error: "تعذّر قراءة حالة التحليل" }, { status: 500 });
  }
}
