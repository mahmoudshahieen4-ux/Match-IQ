import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import type {
  Detection,
  DistributionItem,
  FrameData,
  FrameView,
  MatchSummary,
  ProcessingMetadata,
  TeamId,
  TimelinePoint,
  VideoMetadata,
} from "@/lib/types";

const DISTRIBUTION_COLORS = ["#b7f36b", "#60a5fa", "#f7b955", "#bd91ff", "#ff7385"];
const matchCache = new Map<
  string,
  { modifiedAt: number; size: number; value: MatchData }
>();

export interface MatchData {
  frames: FrameData[];
  videoMetadata: VideoMetadata | null;
  processingMetadata: ProcessingMetadata | null;
  statistics: Record<string, unknown> | null;
}

function record(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function isTeamId(value: unknown): value is TeamId {
  return typeof value === "string" || (typeof value === "number" && Number.isFinite(value));
}

function nullableNumber(value: unknown, fieldName: string): number | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`Invalid ${fieldName}`);
  }
  return value;
}

function nullableString(value: unknown, fieldName: string): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== "string") throw new Error(`Invalid ${fieldName}`);
  return value;
}

function parseDetection(value: unknown): Detection {
  const input = record(value);
  if (!input) throw new Error("Invalid detection record");

  const bbox = input.bbox;
  const confidence = input.confidence ?? input.conf;
  if (
    typeof input.class_id !== "number" ||
    !Number.isInteger(input.class_id) ||
    typeof input.class_name !== "string" ||
    typeof confidence !== "number" ||
    !Number.isFinite(confidence) ||
    confidence < 0 ||
    confidence > 1 ||
    !Array.isArray(bbox) ||
    bbox.length !== 4 ||
    !bbox.every((coordinate) => typeof coordinate === "number" && Number.isFinite(coordinate)) ||
    bbox[0] < 0 ||
    bbox[1] < 0 ||
    bbox[2] <= bbox[0] ||
    bbox[3] <= bbox[1]
  ) {
    throw new Error("Invalid detection record");
  }

  const trackId = input.track_id === "" ? null : input.track_id;
  const teamId = input.team_id === "" ? null : input.team_id;
  const teamConfidence = input.team_confidence ?? input.team_vote_confidence;
  const role =
    input.role === "outfield_player" ||
    input.role === "player" ||
    input.role === "goalkeeper" ||
    input.role === "referee" ||
    input.role === "out_of_pitch_person" ||
    input.role === "sports_ball" ||
    input.role === "unknown"
      ? input.role
      : undefined;
  const explicitOnPitch =
    typeof input.on_pitch === "boolean" ? input.on_pitch : null;
  const onPitch =
    explicitOnPitch ??
    (role === "out_of_pitch_person"
      ? false
      : role === "outfield_player" ||
          role === "player" ||
          role === "goalkeeper" ||
          role === "referee"
        ? true
        : null);
  if (
    (trackId !== undefined && trackId !== null && !isTeamId(trackId)) ||
    (teamId !== undefined && teamId !== null && !isTeamId(teamId)) ||
    (teamConfidence !== undefined &&
      teamConfidence !== null &&
      (typeof teamConfidence !== "number" ||
        !Number.isFinite(teamConfidence) ||
        teamConfidence < 0 ||
        teamConfidence > 1))
  ) {
    throw new Error("Invalid tracking or team assignment");
  }

  return {
    class_id: input.class_id,
    class_name: input.class_name,
    confidence,
    bbox: [bbox[0], bbox[1], bbox[2], bbox[3]],
    track_id: trackId == null ? null : trackId,
    team_id: teamId == null ? null : teamId,
    team_confidence: teamConfidence == null ? null : teamConfidence,
    role,
    is_out_of_pitch:
      typeof input.is_out_of_pitch === "boolean"
        ? input.is_out_of_pitch
        : role === "out_of_pitch_person"
          ? true
          : undefined,
    on_pitch: onPitch,
  };
}

function parseFrames(value: unknown): FrameData[] {
  if (!Array.isArray(value)) throw new Error("Match JSON must contain a frame array");
  const seenFrames = new Set<string>();

  return value.map((entry, index) => {
    const input = record(entry);
    if (
      !input ||
      typeof input.frame !== "string" ||
      !/^frame_\d{5}\.jpg$/.test(input.frame) ||
      !Array.isArray(input.detections)
    ) {
      throw new Error("Invalid frame record");
    }
    if (seenFrames.has(input.frame)) throw new Error("Duplicate frame record");
    seenFrames.add(input.frame);

    const frameIndex = input.frame_index ?? index;
    const timestamp = nullableNumber(input.timestamp, "frame timestamp");
    const sourceFrameIndex = input.source_frame_index;
    if (
      typeof frameIndex !== "number" ||
      !Number.isInteger(frameIndex) ||
      frameIndex < 0 ||
      (input.timestamp !== undefined &&
        input.timestamp !== null &&
        (timestamp === null || timestamp < 0)) ||
      (sourceFrameIndex !== undefined &&
        sourceFrameIndex !== null &&
        (typeof sourceFrameIndex !== "number" ||
          !Number.isInteger(sourceFrameIndex) ||
          sourceFrameIndex < 0))
    ) {
      throw new Error("Invalid frame metadata");
    }

    return {
      frame_index: frameIndex,
      source_frame_index: typeof sourceFrameIndex === "number" ? sourceFrameIndex : null,
      timestamp,
      frame: input.frame,
      detections: input.detections.map(parseDetection),
    };
  });
}

function parseMetadata(value: unknown, expectedMatchId: string): MatchData {
  const input = record(value);
  if (
    !Array.isArray(value) &&
    (!input ||
      ![1, 2].includes(input.schema_version as number) ||
      input.match_id !== expectedMatchId ||
      !record(input.video_metadata) ||
      !record(input.processing_metadata))
  ) {
    throw new Error("Invalid unified match metadata");
  }
  const frames = Array.isArray(value) ? parseFrames(value) : parseFrames(input?.frames);
  const video = record(input?.video_metadata);
  const processing = record(input?.processing_metadata);

  const videoMetadata = video
    ? {
        fps: nullableNumber(video.fps, "video FPS"),
        width: nullableNumber(video.width, "video width"),
        height: nullableNumber(video.height, "video height"),
        duration: nullableNumber(video.duration, "video duration"),
      }
    : null;
  const processingMetadata = processing
    ? {
        target_fps: nullableNumber(processing.target_fps, "target FPS"),
        frame_width: nullableNumber(processing.frame_width, "processed frame width"),
        frame_height: nullableNumber(processing.frame_height, "processed frame height"),
        detector: nullableString(processing.detector, "detector name"),
        tracker: nullableString(processing.tracker, "tracker name"),
        team_classifier: nullableString(processing.team_classifier, "team classifier"),
        processing_started_at: nullableString(processing.processing_started_at, "processing start"),
        processing_finished_at: nullableString(processing.processing_finished_at, "processing finish"),
        detector_weights: nullableString(processing.detector_weights, "detector weights"),
        tracker_config: nullableString(processing.tracker_config, "tracker config"),
        team_feature_model: nullableString(processing.team_feature_model, "feature model"),
        pipeline_version: nullableString(processing.pipeline_version, "pipeline version"),
        pitch_top_ratio: nullableNumber(processing.pitch_top_ratio, "pitch top ratio"),
        pitch_filter: record(processing.pitch_filter) ?? undefined,
      }
    : null;
  if (
    (videoMetadata &&
      ((videoMetadata.fps !== null && videoMetadata.fps <= 0) ||
        (videoMetadata.width !== null &&
          (!Number.isInteger(videoMetadata.width) || videoMetadata.width <= 0)) ||
        (videoMetadata.height !== null &&
          (!Number.isInteger(videoMetadata.height) || videoMetadata.height <= 0)) ||
        (videoMetadata.duration !== null && videoMetadata.duration < 0))) ||
    (processingMetadata &&
      ((processingMetadata.target_fps !== null && processingMetadata.target_fps <= 0) ||
        (processingMetadata.frame_width !== null &&
          (!Number.isInteger(processingMetadata.frame_width) ||
            processingMetadata.frame_width <= 0)) ||
        (processingMetadata.frame_height !== null &&
          (!Number.isInteger(processingMetadata.frame_height) ||
            processingMetadata.frame_height <= 0))))
  ) {
    throw new Error("Invalid match metadata values");
  }
  if (
    processingMetadata &&
    frames.some((frame) =>
      frame.detections.some(
        (detection) =>
          (processingMetadata.frame_width !== null &&
            detection.bbox[2] > processingMetadata.frame_width) ||
          (processingMetadata.frame_height !== null &&
            detection.bbox[3] > processingMetadata.frame_height),
      ),
    )
  ) {
    throw new Error("Detection bounding box exceeds processed frame bounds");
  }

  const fallbackFrameHeight = Array.isArray(value) ? 720 : null;
  const frameHeightForRole =
    processingMetadata?.frame_height ?? fallbackFrameHeight;
  const pitchTopRatio =
    processingMetadata?.pitch_top_ratio ?? (frameHeightForRole ? 0.42 : null);
  if (pitchTopRatio !== null && frameHeightForRole) {
    for (const frame of frames) {
      for (const detection of frame.detections) {
        if (
          detection.class_name === "person" &&
          detection.role === undefined
        ) {
          const outOfPitch = detection.bbox[3] < frameHeightForRole * pitchTopRatio;
          detection.role = outOfPitch ? "out_of_pitch_person" : "outfield_player";
          detection.is_out_of_pitch = outOfPitch;
          detection.on_pitch = !outOfPitch;
          if (outOfPitch) {
            detection.team_id = null;
            detection.team_confidence = null;
          }
        }
      }
    }
  }

  const statistics =
    record(input?.statistics) as Record<string, unknown> | null;
  return { frames, videoMetadata, processingMetadata, statistics };
}

export function isValidMatchId(id: string): boolean {
  return /^[A-Za-z0-9_-]{1,128}$/.test(id);
}

function outputDirectory(): string {
  return process.env.MATCHIQ_DATA_DIR
    ? path.resolve(process.env.MATCHIQ_DATA_DIR)
    : path.resolve(process.cwd(), "..", "outputs");
}

async function readCachedMatch(filePath: string): Promise<MatchData> {
  const metadata = await stat(filePath);
  const cached = matchCache.get(filePath);
  if (cached && cached.modifiedAt === metadata.mtimeMs && cached.size === metadata.size) {
    return cached.value;
  }
  const content = await readFile(filePath, "utf8");
  const parsed = parseMetadata(JSON.parse(content) as unknown, path.basename(filePath, ".json"));
  matchCache.set(filePath, {
    modifiedAt: metadata.mtimeMs,
    size: metadata.size,
    value: parsed,
  });
  return parsed;
}

export async function readMatchData(matchId: string): Promise<MatchData> {
  const directory = outputDirectory();
  const unifiedPath = path.join(directory, "matches", `${matchId}.json`);
  try {
    return await readCachedMatch(unifiedPath);
  } catch (error) {
    if (!(error instanceof Error && "code" in error && error.code === "ENOENT")) throw error;
  }

  const legacyPath = path.join(directory, "detections", `${matchId}.json`);
  return readCachedMatch(legacyPath);
}

export async function readMatchFrames(matchId: string): Promise<FrameData[]> {
  return (await readMatchData(matchId)).frames;
}

function buildTeamDistribution(frames: FrameData[]): DistributionItem[] {
  const votesByPlayer = new Map<string, Map<string, number>>();
  const trackedPlayers = new Set<string>();

  for (const frame of frames) {
    for (const detection of frame.detections) {
      if (
        detection.class_name !== "person"
        || detection.track_id === null
        || detection.on_pitch !== true
        || detection.role === "referee"
        || detection.role === "goalkeeper"
      ) continue;
      const playerId = String(detection.track_id);
      trackedPlayers.add(playerId);
      if (detection.team_id === null) continue;
      const votes = votesByPlayer.get(playerId) ?? new Map<string, number>();
      const teamId = String(detection.team_id);
      votes.set(teamId, (votes.get(teamId) ?? 0) + 1);
      votesByPlayer.set(playerId, votes);
    }
  }

  if (trackedPlayers.size === 0) return [];
  const assignedTeams = new Map<string, Set<string>>();
  const unassignedPlayers = new Set<string>();
  for (const playerId of trackedPlayers) {
    const votes = Array.from(votesByPlayer.get(playerId) ?? []).sort(
      (left, right) => right[1] - left[1],
    );
    if (!votes.length || (votes.length > 1 && votes[0][1] === votes[1][1])) {
      unassignedPlayers.add(playerId);
      continue;
    }
    const teamPlayers = assignedTeams.get(votes[0][0]) ?? new Set<string>();
    teamPlayers.add(playerId);
    assignedTeams.set(votes[0][0], teamPlayers);
  }

  const entries = Array.from(assignedTeams, ([teamId, players]) => ({
    name: `الفريق ${teamId}`,
    count: players.size,
  })).sort((left, right) => left.name.localeCompare(right.name));
  if (unassignedPlayers.size > 0) {
    entries.push({ name: "تصنيف يحتاج مراجعة", count: unassignedPlayers.size });
  }
  return entries.map((entry, index) => ({
    ...entry,
    color: DISTRIBUTION_COLORS[index % DISTRIBUTION_COLORS.length],
  }));
}

export function buildMatchSummary(matchId: string, data: MatchData): MatchSummary {
  const { frames } = data;
  const allDetections = frames.flatMap((frame) => frame.detections);
  const people = allDetections.filter(
    (detection) => detection.class_name === "person",
  );
  const onPitchPlayers = allDetections.filter(
    (detection) =>
      detection.class_name === "person" &&
      detection.on_pitch === true &&
      detection.role !== "referee" &&
      detection.role !== "unknown" &&
      (detection.team_id !== null || detection.role === "goalkeeper"),
  );
  const onPitchPeople = allDetections.filter(
    (detection) =>
      detection.class_name === "person" &&
      detection.on_pitch === true,
  );
  const trackedPeople = new Set(
    onPitchPlayers
      .filter((detection) => detection.track_id !== null)
      .map((detection) => String(detection.track_id)),
  );
  const hasUntrackedPeople = onPitchPlayers.some((detection) => detection.track_id === null);
  const uniquePlayers =
    hasUntrackedPeople && onPitchPlayers.length > 0 ? null : trackedPeople.size;
  const uncertainPitchTracks = new Set(
    allDetections
      .filter((detection) => detection.class_name === "person" && detection.on_pitch === null)
      .map((detection) => detection.track_id)
      .filter((trackId): trackId is TeamId => trackId !== null)
      .map(String),
  );
  const refereeTracks = new Set(
    allDetections
      .filter((detection) => detection.class_name === "person" && detection.role === "referee")
      .map((detection) => detection.track_id)
      .filter((trackId): trackId is TeamId => trackId !== null)
      .map(String),
  );
  const goalkeeperTracks = new Set(
    allDetections
      .filter((detection) => detection.class_name === "person" && detection.role === "goalkeeper")
      .map((detection) => detection.track_id)
      .filter((trackId): trackId is TeamId => trackId !== null)
      .map(String),
  );
  const unassignedPitchTracks = new Set(
    onPitchPeople
      .filter(
        (detection) =>
          detection.team_id === null &&
          detection.role !== "referee" &&
          detection.role !== "goalkeeper" &&
          detection.track_id !== null,
      )
      .map((detection) => String(detection.track_id)),
  );
  const unassignedPitchDetections = onPitchPeople.filter(
    (detection) =>
      detection.team_id === null &&
      detection.role !== "referee" &&
      detection.role !== "goalkeeper",
  ).length;
  const timeline: TimelinePoint[] = frames.map((frame) => ({
    frameIndex: frame.frame_index,
    frame: frame.frame,
    people: frame.detections.filter(
      (detection) =>
        detection.class_name === "person" &&
        detection.on_pitch === true,
    ).length,
    objects: frame.detections.length,
  }));

  return {
    id: matchId,
    frameCount: frames.length,
    detectionsCount: allDetections.length,
    personDetections: people.length,
    onPitchPersonDetections: onPitchPeople.length,
    offPitchPersonDetections: allDetections.filter(
      (detection) =>
        detection.class_name === "person" &&
        (detection.on_pitch === false || detection.role === "out_of_pitch_person"),
    ).length,
    uncertainPitchDetections: allDetections.filter(
      (detection) => detection.class_name === "person" && detection.on_pitch === null,
    ).length,
    playersDetected: uniquePlayers ?? onPitchPlayers.length,
    uniquePlayers,
    totalBallDetections: allDetections.filter(
      (detection) => detection.class_name === "sports ball",
    ).length,
    averageObjectsPerFrame: frames.length ? allDetections.length / frames.length : 0,
    teamDistribution: buildTeamDistribution(frames),
    timeline,
    videoMetadata: data.videoMetadata,
    processingMetadata: data.processingMetadata,
    refereeTracks: refereeTracks.size,
    goalkeeperTracks: goalkeeperTracks.size,
    unknownPitchTracks: uncertainPitchTracks.size,
    unassignedPitchTracks: unassignedPitchTracks.size,
    unassignedPitchDetections,
  };
}

export function getFrameAssetPath(
  outputDirectory: string,
  matchId: string,
  fileName: string,
  view: FrameView | "annotated",
): string {
  const directories: Record<FrameView, string[]> = {
    original: ["frames", matchId],
    detection: ["detect", matchId],
    tracking: ["tracking", matchId, "annotated_frames"],
    team: ["team_classification", "visualization", matchId, "annotated_frames"],
  };
  const selectedView = view === "annotated" ? "team" : view;
  return path.join(outputDirectory, ...directories[selectedView], fileName);
}
