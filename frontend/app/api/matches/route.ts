import { readdir } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";
import { readMatchData } from "@/lib/match-data";

function outputDirectory(): string {
  return process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : path.resolve(process.cwd(), "..", "outputs");
}

function matchIdFromFile(name: string): string | null {
  const match = /^([A-Za-z0-9_-]+)\.json$/.exec(name);
  return match ? match[1] : null;
}

export async function GET() {
  const directory = outputDirectory();
  const unifiedDirectory = path.join(directory, "matches");
  const legacyDirectory = path.join(directory, "detections");

  try {
    const names = new Set<string>();
    for (const [folder, suffix] of [
      [unifiedDirectory, ".json"],
      [legacyDirectory, ".json"],
    ] as const) {
      try {
        for (const entry of await readdir(folder, { withFileTypes: true })) {
          if (entry.isFile() && matchIdFromFile(entry.name) !== null) {
            names.add(entry.name.slice(0, -suffix.length));
          }
        }
      } catch (error) {
        if (!(error instanceof Error && "code" in error && error.code === "ENOENT")) throw error;
      }
    }

    const matches = await Promise.all(
      Array.from(names)
        .sort((left, right) => left.localeCompare(right, undefined, { numeric: true }))
        .map(async (id) => {
          try {
            const data = await readMatchData(id);
            return {
              id,
              frameCount: data.frames.length,
              available: data.frames.length > 0,
            };
          } catch {
            return { id, frameCount: 0, available: false };
          }
        }),
    );

    return NextResponse.json({ matches: matches.filter((match) => match.available) });
  } catch (error) {
    console.error("Failed to list MatchIQ matches", error);
    return NextResponse.json({ error: "تعذّر قراءة قائمة المباريات" }, { status: 500 });
  }
}
