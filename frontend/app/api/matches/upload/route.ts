import { spawn } from "node:child_process";
import { closeSync, existsSync, openSync } from "node:fs";
import { mkdir, open, rename, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { NextResponse } from "next/server";
import type { AnalysisJob } from "@/lib/types";

export const runtime = "nodejs";

const MAX_VIDEO_BYTES = 500 * 1024 * 1024;
const SUPPORTED_TYPES: Record<string, string[]> = {
  ".mp4": ["video/mp4", "application/octet-stream"],
  ".m4v": ["video/x-m4v", "video/mp4", "application/octet-stream"],
  ".mov": ["video/quicktime", "application/octet-stream"],
  ".avi": ["video/x-msvideo", "video/avi", "application/octet-stream"],
  ".mkv": ["video/x-matroska", "application/octet-stream"],
  ".webm": ["video/webm", "application/octet-stream"],
};

function projectRoot(): string {
  return process.env.MATCHIQ_PROJECT_ROOT
    ? path.resolve(process.env.MATCHIQ_PROJECT_ROOT)
    : path.resolve(process.cwd(), "..");
}

function outputRoot(): string {
  return process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : path.join(projectRoot(), "outputs");
}

async function writeJob(job: AnalysisJob): Promise<void> {
  const directory = path.join(outputRoot(), "analysis_jobs");
  await mkdir(directory, { recursive: true });
  const destination = path.join(directory, `${job.id}.json`);
  const temporary = `${destination}.tmp`;
  await writeFile(temporary, `${JSON.stringify(job, null, 2)}\n`, "utf8");
  await rename(temporary, destination);
}

async function saveVideo(file: File, destination: string): Promise<void> {
  const handle = await open(destination, "wx");
  const reader = file.stream().getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      let offset = 0;
      while (offset < value.byteLength) {
        const { bytesWritten } = await handle.write(value, offset);
        offset += bytesWritten;
      }
    }
  } catch (error) {
    await handle.close();
    throw error;
  } finally {
    reader.releaseLock();
  }
  await handle.close();
}

function pythonExecutable(root: string): string {
  if (process.env.MATCHIQ_PYTHON) {
    return process.env.MATCHIQ_PYTHON;
  }
  const virtualEnvironmentPython =
    process.platform === "win32"
      ? path.join(root, ".venv", "Scripts", "python.exe")
      : path.join(root, ".venv", "bin", "python");
  return existsSync(virtualEnvironmentPython)
    ? virtualEnvironmentPython
    : process.platform === "win32"
      ? "python"
      : "python3";
}

export async function POST(request: Request) {
  const declaredLength = Number(request.headers.get("content-length"));
  if (Number.isFinite(declaredLength) && declaredLength > MAX_VIDEO_BYTES + 1024 * 1024) {
    return NextResponse.json(
      { error: "حجم الفيديو يتجاوز الحد الأقصى (500 ميغابايت)" },
      { status: 413 },
    );
  }

  let form: FormData;
  try {
    form = await request.formData();
  } catch (error) {
    console.error("Could not parse uploaded MatchIQ video", error);
    return NextResponse.json({ error: "تعذّر قراءة ملف الفيديو" }, { status: 400 });
  }

  const video = form.get("video");
  if (!(video instanceof File) || video.size === 0) {
    return NextResponse.json({ error: "اختر ملف فيديو صالحاً أولاً" }, { status: 400 });
  }
  if (video.size > MAX_VIDEO_BYTES) {
    return NextResponse.json(
      { error: "حجم الفيديو يتجاوز الحد الأقصى (500 ميغابايت)" },
      { status: 413 },
    );
  }

  const extension = path.extname(video.name).toLowerCase();
  const allowedMimeTypes = SUPPORTED_TYPES[extension];
  if (
    !allowedMimeTypes ||
    (video.type !== "" && !allowedMimeTypes.includes(video.type))
  ) {
    return NextResponse.json(
      { error: "صيغة الفيديو غير مدعومة. الصيغ المتاحة: MP4 وMOV وAVI وMKV وWebM" },
      { status: 415 },
    );
  }

  const id = `match_upload_${randomUUID().replaceAll("-", "").slice(0, 16)}`;
  const matchId = id;
  const root = projectRoot();
  const uploadDirectory = path.join(root, "data", "uploads");
  const jobDirectory = path.join(outputRoot(), "analysis_jobs");
  const videoPath = path.join(uploadDirectory, `${id}${extension}`);
  const logPath = path.join(jobDirectory, `${id}.log`);
  const now = new Date().toISOString();
  let job: AnalysisJob = {
    id,
    matchId,
    status: "queued",
    fileName: path.basename(video.name),
    createdAt: now,
    updatedAt: now,
  };

  try {
    await mkdir(uploadDirectory, { recursive: true });
    await mkdir(jobDirectory, { recursive: true });
    await saveVideo(video, videoPath);
    await writeJob(job);

    job = { ...job, status: "running", updatedAt: new Date().toISOString() };
    await writeJob(job);

    const logDescriptor = openSync(logPath, "a");
    let child;
    try {
      child = spawn(
        pythonExecutable(root),
        ["-m", "backend.pipeline.pipeline", "--video", videoPath],
        {
          cwd: root,
          env: {
            ...process.env,
            PYTHONPATH: [root, process.env.PYTHONPATH]
              .filter(Boolean)
              .join(path.delimiter),
          },
          stdio: ["ignore", logDescriptor, logDescriptor],
        },
      );
    } finally {
      closeSync(logDescriptor);
    }

    let settled = false;
    child.once("error", (error) => {
      if (settled) return;
      settled = true;
      console.error(`Failed to start MatchIQ analysis ${id}`, error);
      void writeJob({
        ...job,
        status: "failed",
        updatedAt: new Date().toISOString(),
        error: "تعذّر تشغيل محلل الفيديو على الخادم",
      }).catch((writeError: unknown) => {
        console.error(`Could not save failed analysis status for ${id}`, writeError);
      });
    });
    child.once("close", (code) => {
      if (settled) return;
      settled = true;
      const resultExists = existsSync(
        path.join(outputRoot(), "matches", `${matchId}.json`),
      );
      const completed = code === 0 && resultExists;
      const finalJob: AnalysisJob = {
        ...job,
        status: completed ? "completed" : "failed",
        updatedAt: new Date().toISOString(),
        ...(completed
          ? {}
          : { error: "فشل تحليل الفيديو. راجع سجل التحليل على الخادم." }),
      };
      if (!completed) {
        console.error(`MatchIQ analysis ${id} exited with code ${code}`);
      }
      void writeJob(finalJob).catch((error: unknown) => {
        console.error(`Could not save analysis status for ${id}`, error);
      });
    });

    return NextResponse.json({ job }, { status: 202 });
  } catch (error) {
    console.error(`Could not queue MatchIQ video ${id}`, error);
    const failedJob: AnalysisJob = {
      ...job,
      status: "failed",
      updatedAt: new Date().toISOString(),
      error: "تعذّر حفظ الفيديو أو بدء التحليل",
    };
    try {
      await writeJob(failedJob);
    } catch (writeError) {
      console.error(`Could not save upload failure status for ${id}`, writeError);
    }
    return NextResponse.json(
      { error: failedJob.error },
      { status: 500 },
    );
  }
}
