import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import type { Point } from "@/lib/types";
import type {
  Detection,
  DistributionItem,
  FrameData,
  FrameView,
  MatchMoment,
  MatchSummary,
  PlayerPossession,
  PossessionAnalysis,
  ProcessingMetadata,
  TeamId,
  TeamPossession,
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
///////////////////////////////////////////////////////////////////


// حدود الثقة قابلة للمعايرة حسب نتائج الـ Pipeline.
const MIN_TEAM_CONFIDENCE = 0.55;
const MIN_TEAM_VOTE_SHARE = 0.6;
const MIN_TEAM_VOTE_MARGIN = 0.15;

function parsePitchPolygon(value: unknown): Point[] | undefined {
  if (!Array.isArray(value) || value.length < 3) {
    return undefined;
  }

  const points: Point[] = [];

  for (const point of value) {
    if (
      !Array.isArray(point) ||
      point.length !== 2 ||
      typeof point[0] !== "number" ||
      typeof point[1] !== "number" ||
      !Number.isFinite(point[0]) ||
      !Number.isFinite(point[1])
    ) {
      throw new Error("Invalid pitch polygon");
    }

    points.push([point[0], point[1]]);
  }

  return points;
}

// اختبار هل نقطة تقع داخل Polygon.
function isPointInsidePolygon(point: Point, polygon: Point[]): boolean {
  const [x, y] = point;
  let inside = false;

  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i];
    const [xj, yj] = polygon[j];

    const intersects =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;

    if (intersects) {
      inside = !inside;
    }
  }

  return inside;
}

// نقطة القدم: منتصف أسفل Bounding Box.
function getFootPoint(bbox: Detection["bbox"]): Point {
  const [x1, , x2, y2] = bbox;

  return [(x1 + x2) / 2, y2];
}

function isEligiblePlayer(detection: Detection): boolean {
  if (detection.class_name !== "person" || detection.on_pitch !== true) {
    return false;
  }

  if (
    detection.role === "referee" ||
    detection.role === "unknown" ||
    detection.role === "out_of_pitch_person" ||
    detection.role === "sports_ball"
  ) {
    return false;
  }

  return true;
}

function isEligibleTeamMember(detection: Detection): boolean {
  return (
    isEligiblePlayer(detection) &&
    detection.track_id !== null &&
    detection.team_id !== null
  );
}

function isEligiblePossessionPlayer(detection: Detection): boolean {
  if (
    detection.class_name !== "person" ||
    detection.role === "referee" ||
    detection.role === "unknown" ||
    detection.role === "out_of_pitch_person" ||
    detection.role === "sports_ball" ||
    detection.is_out_of_pitch === true ||
    detection.on_pitch === false
  ) {
    return false;
  }

  return (
    detection.on_pitch === true ||
    detection.role === "player" ||
    detection.role === "outfield_player" ||
    detection.role === "goalkeeper"
  );
}
///////////////////////////////////////////////////////////////////////////////




function parseDetection(value: unknown): Detection {
  const input = record(value);

  if (!input) {
    throw new Error("Invalid detection record");
  }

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
    !bbox.every(
      (coordinate) =>
        typeof coordinate === "number" && Number.isFinite(coordinate),
    ) ||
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

  const validRoles = [
    "player",
    "outfield_player",
    "goalkeeper",
    "referee",
    "out_of_pitch_person",
    "sports_ball",
    "unknown",
  ] as const;

  const role = validRoles.includes(input.role as (typeof validRoles)[number])
    ? (input.role as Detection["role"])
    : undefined;

  const explicitOnPitch =
    typeof input.on_pitch === "boolean" ? input.on_pitch : null;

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

  let onPitch = explicitOnPitch;

  if (onPitch === null) {
    if (role === "out_of_pitch_person") {
      onPitch = false;
    } else if (
      role === "player" ||
      role === "outfield_player" ||
      role === "goalkeeper" ||
      role === "referee"
    ) {
      onPitch = true;
    }
  }

  let normalizedTeamId = teamId == null ? null : teamId;

  let normalizedTeamConfidence = teamConfidence == null ? null : teamConfidence;

  const isOutOfPitch =
    typeof input.is_out_of_pitch === "boolean"
      ? input.is_out_of_pitch
      : role === "out_of_pitch_person"
        ? true
        : onPitch === false;

  // لا نسمح بإسناد فريق لحكم أو شخص خارج الملعب.
  if (
    role === "referee" ||
    role === "out_of_pitch_person" ||
    role === "unknown" ||
    role === "sports_ball" ||
    isOutOfPitch === true
  ) {
    normalizedTeamId = null;
    normalizedTeamConfidence = null;
  }

  // إذا كانت البيانات متناقضة، لا نخمن التصنيف.
  if (explicitOnPitch === true && role === "out_of_pitch_person") {
    onPitch = null;
    normalizedTeamId = null;
    normalizedTeamConfidence = null;
  }

  return {
    class_id: input.class_id,
    class_name: input.class_name,
    confidence,

    bbox: [bbox[0], bbox[1], bbox[2], bbox[3]],

    track_id: trackId == null ? null : trackId,

    team_id: normalizedTeamId,

    team_confidence: normalizedTeamConfidence,

    role,

    is_out_of_pitch: isOutOfPitch,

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

const processingMetadata: ProcessingMetadata | null = processing
  ? {
      target_fps: nullableNumber(processing.target_fps, "target FPS"),

      frame_width: nullableNumber(
        processing.frame_width,
        "processed frame width",
      ),

      frame_height: nullableNumber(
        processing.frame_height,
        "processed frame height",
      ),

      detector: nullableString(processing.detector, "detector name"),

      tracker: nullableString(processing.tracker, "tracker name"),

      team_classifier: nullableString(
        processing.team_classifier,
        "team classifier",
      ),

      processing_started_at: nullableString(
        processing.processing_started_at,
        "processing start",
      ),

      processing_finished_at: nullableString(
        processing.processing_finished_at,
        "processing finish",
      ),

      detector_weights: nullableString(
        processing.detector_weights,
        "detector weights",
      ),

      tracker_config: nullableString(
        processing.tracker_config,
        "tracker config",
      ),

      team_feature_model: nullableString(
        processing.team_feature_model,
        "feature model",
      ),

      pipeline_version: nullableString(
        processing.pipeline_version,
        "pipeline version",
      ),

      pitch_top_ratio: nullableNumber(
        processing.pitch_top_ratio,
        "pitch top ratio",
      ),

      pitch_polygon: parsePitchPolygon(processing.pitch_polygon),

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

const pitchPolygon = processingMetadata?.pitch_polygon;

if (pitchPolygon) {
  for (const frame of frames) {
    for (const detection of frame.detections) {
      if (
        detection.class_name !== "person" ||
        detection.on_pitch !== null ||
        detection.role !== undefined
      ) {
        continue;
      }

      const footPoint = getFootPoint(detection.bbox);

      const insidePitch = isPointInsidePolygon(footPoint, pitchPolygon);

      detection.on_pitch = insidePitch;

      detection.is_out_of_pitch = !insidePitch;

      detection.role = insidePitch ? "player" : "out_of_pitch_person";

      if (!insidePitch) {
        detection.team_id = null;
        detection.team_confidence = null;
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
  type TeamVote = {
    totalWeight: number;
    observations: number;
    confidenceSum: number;
  };

  const votesByPlayer = new Map<string, Map<string, TeamVote>>();

  const trackedPlayers = new Set<string>();

  for (const frame of frames) {
    for (const detection of frame.detections) {
      if (!isEligiblePlayer(detection)) {
        continue;
      }

      if (detection.track_id === null) {
        continue;
      }

      const playerId = String(detection.track_id);

      trackedPlayers.add(playerId);

      if (!isEligibleTeamMember(detection)) {
        continue;
      }

      const teamId = String(detection.team_id);

      const confidence = detection.team_confidence ?? 0.5;

      const votes = votesByPlayer.get(playerId) ?? new Map<string, TeamVote>();

      const current = votes.get(teamId) ?? {
        totalWeight: 0,
        observations: 0,
        confidenceSum: 0,
      };

      current.totalWeight += confidence;
      current.observations += 1;
      current.confidenceSum += confidence;

      votes.set(teamId, current);

      votesByPlayer.set(playerId, votes);
    }
  }

  const assignedTeams = new Map<string, Set<string>>();

  const unassignedPlayers = new Set<string>();

  for (const playerId of trackedPlayers) {
    const votes = Array.from(votesByPlayer.get(playerId) ?? []).sort(
      (a, b) => b[1].totalWeight - a[1].totalWeight,
    );

    if (votes.length === 0) {
      unassignedPlayers.add(playerId);
      continue;
    }

    const [winnerTeam, winnerVote] = votes[0];

    const totalWeight = votes.reduce(
      (sum, [, vote]) => sum + vote.totalWeight,
      0,
    );

    const secondWeight = votes[1]?.[1].totalWeight ?? 0;

    const winnerShare =
      totalWeight > 0 ? winnerVote.totalWeight / totalWeight : 0;

    const winnerAverageConfidence =
      winnerVote.observations > 0
        ? winnerVote.confidenceSum / winnerVote.observations
        : 0;

    const voteMargin =
      totalWeight > 0
        ? (winnerVote.totalWeight - secondWeight) / totalWeight
        : 0;

    const isReliable =
      winnerAverageConfidence >= MIN_TEAM_CONFIDENCE &&
      winnerShare >= MIN_TEAM_VOTE_SHARE &&
      voteMargin >= MIN_TEAM_VOTE_MARGIN;

    if (!isReliable) {
      unassignedPlayers.add(playerId);
      continue;
    }

    const players = assignedTeams.get(winnerTeam) ?? new Set<string>();

    players.add(playerId);

    assignedTeams.set(winnerTeam, players);
  }

  const entries: DistributionItem[] = [];

  for (const [teamId, players] of assignedTeams) {
    entries.push({
      name: `الفريق ${teamId}`,
      count: players.size,
      color: "",
    });
  }

  if (unassignedPlayers.size > 0) {
    entries.push({
      name: "تصنيف يحتاج مراجعة",
      count: unassignedPlayers.size,
      color: "",
    });
  }

  entries.sort((a, b) => a.name.localeCompare(b.name));

  return entries.map((entry, index) => ({
    ...entry,
    color: DISTRIBUTION_COLORS[index % DISTRIBUTION_COLORS.length],
  }));
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}

function frameInterval(
  frames: FrameData[],
  index: number,
  fallbackInterval: number,
  medianInterval: number,
): number {
  const current = frames[index]?.timestamp;
  const next = frames[index + 1]?.timestamp;
  if (current !== null && next !== null && current !== undefined && next !== undefined) {
    const interval = next - current;
    if (Number.isFinite(interval) && interval > 0) {
      return Math.min(interval, medianInterval > 0 ? medianInterval * 1.5 : interval);
    }
  }
  return fallbackInterval;
}

function buildPossessionAnalysis(
  frames: FrameData[],
  targetFps: number | null,
): PossessionAnalysis {
  const timestampIntervals = frames.slice(1).flatMap((frame, index) => {
    const previous = frames[index].timestamp;
    const current = frame.timestamp;
    return previous !== null &&
      current !== null &&
      previous !== undefined &&
      current !== undefined &&
      current > previous
      ? [current - previous]
      : [];
  });
  const fallbackInterval =
    targetFps !== null && Number.isFinite(targetFps) && targetFps > 0
      ? 1 / targetFps
      : 0;
  const typicalInterval = median(timestampIntervals) || fallbackInterval;
  const snapshots: Array<{
    frameIndex: number;
    timestamp: number | null;
    teamId: TeamId;
  }> = [];
  const teamStats = new Map<string, TeamPossession>();
  const playerStats = new Map<string, PlayerPossession>();
  let observedBallFrames = 0;
  let controlledBallFrames = 0;
  let controlledSeconds = 0;

  for (const frame of frames) {
    for (const detection of frame.detections) {
      if (
        !isEligiblePossessionPlayer(detection) ||
        detection.team_id === null ||
        (detection.team_confidence ?? 0.5) < MIN_TEAM_CONFIDENCE
      ) {
        continue;
      }

      const teamKey = String(detection.team_id);
      if (!teamStats.has(teamKey)) {
        teamStats.set(teamKey, {
          teamId: detection.team_id,
          seconds: 0,
          percentage: 0,
          frames: 0,
        });
      }
    }
  }

  frames.forEach((frame, frameIndex) => {
    const balls = frame.detections.filter(
      (detection) =>
        detection.class_name === "sports ball" &&
        detection.confidence >= 0.1,
    );
    if (balls.length === 0) return;
    observedBallFrames += 1;

    const players = frame.detections.filter(
      (detection) =>
        isEligiblePossessionPlayer(detection) &&
        detection.team_id !== null &&
        detection.track_id !== null &&
        (detection.team_confidence ?? 0.5) >= MIN_TEAM_CONFIDENCE,
    );
    let bestPossession:
      | {
          player: Detection;
          confidence: number;
        }
      | undefined;

    for (const ball of balls) {
      const ballX = (ball.bbox[0] + ball.bbox[2]) / 2;
      const ballY = (ball.bbox[1] + ball.bbox[3]) / 2;
      const candidates = players
        .map((player) => {
          const [x1, y1, x2, y2] = player.bbox;
          const playerHeight = y2 - y1;
          const tolerance = Math.max(18, playerHeight * 1.2);
          const distance = Math.hypot(
            ballX - (x1 + x2) / 2,
            ballY - y2,
          );
          return {
            player,
            normalizedDistance: distance / tolerance,
          };
        })
        .sort((left, right) => left.normalizedDistance - right.normalizedDistance);

      const nearest = candidates[0];
      if (!nearest || nearest.normalizedDistance > 1) continue;
      const second = candidates[1];
      const separation = second
        ? Math.min(
            1,
            (second.normalizedDistance - nearest.normalizedDistance) /
              Math.max(second.normalizedDistance, 0.01),
          )
        : 1;
      if (second && second.normalizedDistance <= 1 && separation < 0.2) {
        continue;
      }

      const playerTeamConfidence = nearest.player.team_confidence ?? 0.5;
      const confidence =
        ball.confidence *
        nearest.player.confidence *
        playerTeamConfidence *
        Math.max(0, 1 - nearest.normalizedDistance) *
        separation;
      if (confidence < 0.01) continue;
      if (!bestPossession || confidence > bestPossession.confidence) {
        bestPossession = {
          player: nearest.player,
          confidence,
        };
      }
    }

    if (!bestPossession) return;
    const { player } = bestPossession;
    if (player.team_id === null || player.track_id === null) return;

    const duration = frameInterval(
      frames,
      frameIndex,
      fallbackInterval,
      typicalInterval,
    );
    const teamKey = String(player.team_id);
    const playerKey = `${teamKey}:${String(player.track_id)}`;
    const team = teamStats.get(teamKey) ?? {
      teamId: player.team_id,
      seconds: 0,
      percentage: 0,
      frames: 0,
    };
    team.seconds += duration;
    team.frames += 1;
    teamStats.set(teamKey, team);

    const playerPossession = playerStats.get(playerKey) ?? {
      trackId: player.track_id,
      teamId: player.team_id,
      seconds: 0,
      percentage: 0,
      frames: 0,
    };
    playerPossession.seconds += duration;
    playerPossession.frames += 1;
    playerStats.set(playerKey, playerPossession);
    controlledBallFrames += 1;
    controlledSeconds += duration;
    snapshots.push({
      frameIndex,
      timestamp: frame.timestamp,
      teamId: player.team_id,
    });
  });

  const controlledBallObservations = snapshots.length;
  const teams: TeamPossession[] = Array.from(teamStats.values())
    .map((team) => ({
      ...team,
      seconds: Number(team.seconds.toFixed(2)),
      percentage: controlledBallObservations
        ? Number(((team.frames / controlledBallObservations) * 100).toFixed(1))
        : 0,
    }))
    .sort((left, right) => right.seconds - left.seconds);
  const topPlayers: PlayerPossession[] = Array.from(playerStats.values())
    .map((player) => ({
      ...player,
      seconds: Number(player.seconds.toFixed(2)),
      percentage: controlledBallObservations
        ? Number(((player.frames / controlledBallObservations) * 100).toFixed(1))
        : 0,
    }))
    .sort((left, right) => right.seconds - left.seconds)
    .slice(0, 5);

  const moments: MatchMoment[] = [];
  for (let index = 1; index < snapshots.length - 1; index += 1) {
    const previous = snapshots[index - 1];
    const current = snapshots[index];
    const next = snapshots[index + 1];
    if (
      String(previous.teamId) === String(current.teamId) ||
      String(current.teamId) !== String(next.teamId)
    ) {
      continue;
    }
    if (
      previous.timestamp !== null &&
      next.timestamp !== null &&
      next.timestamp - previous.timestamp > Math.max(2, typicalInterval * 4)
    ) {
      continue;
    }
    moments.push({
      kind: "possession_change",
      frameIndex: current.frameIndex,
      timestamp: current.timestamp,
      title: `انتقال الاستحواذ إلى الفريق ${current.teamId}`,
      detail: `تغيّر الفريق الأقرب للكرة من الفريق ${previous.teamId} إلى الفريق ${current.teamId}.`,
    });
  }

  const peopleCounts = frames.map(
    (frame) => frame.detections.filter(isEligiblePlayer).length,
  );
  const peopleMedian = median(peopleCounts);
  const activityThreshold = peopleMedian + Math.max(2, peopleMedian * 0.2);
  const activityPeaks: Array<{ moment: MatchMoment; count: number }> = [];
  for (let index = 1; index < peopleCounts.length - 1; index += 1) {
    const count = peopleCounts[index];
    if (
      count >= activityThreshold &&
      count > peopleCounts[index - 1] &&
      count >= peopleCounts[index + 1]
    ) {
      activityPeaks.push({
        count,
        moment: {
          kind: "activity_peak",
          frameIndex: frames[index].frame_index,
          timestamp: frames[index].timestamp,
          title: "ذروة في رصد اللاعبين",
          detail: `رُصد ${count.toLocaleString("ar")} لاعباً داخل الملعب في هذا الإطار.`,
        },
      });
    }
  }
  moments.push(
    ...activityPeaks
      .sort((left, right) => right.count - left.count)
      .slice(0, 3)
      .map(({ moment }) => moment),
  );
  moments.sort((left, right) => {
    const leftTime = left.timestamp ?? left.frameIndex * fallbackInterval;
    const rightTime = right.timestamp ?? right.frameIndex * fallbackInterval;
    return leftTime - rightTime;
  });

  return {
    teams,
    topPlayers,
    moments: moments.slice(0, 8),
    controlledSeconds: Number(controlledSeconds.toFixed(2)),
    analyzedFrameCount: frames.length,
    observedBallFrames,
    controlledBallFrames,
    ballTrackingCoverage: observedBallFrames
      ? Number(((controlledBallFrames / observedBallFrames) * 100).toFixed(1))
      : 0,
  };
}



export function buildMatchSummary(
  matchId: string,
  data: MatchData,
): MatchSummary {
  const { frames } = data;

  const allDetections = frames.flatMap((frame) => frame.detections);

  const people = allDetections.filter((d) => d.class_name === "person");

  const onPitchPeople = people.filter((d) => d.on_pitch === true);

  const eligiblePlayers = people.filter(isEligiblePlayer);

  const trackedPlayers = new Set(
    eligiblePlayers
      .filter((d) => d.track_id !== null)
      .map((d) => String(d.track_id)),
  );

  const hasUntrackedPlayers = eligiblePlayers.some((d) => d.track_id === null);

  const uniquePlayers = hasUntrackedPlayers ? null : trackedPlayers.size;

  const uncertainPitchTracks = new Set(
    people
      .filter((d) => d.on_pitch === null)
      .map((d) => d.track_id)
      .filter((id): id is TeamId => id !== null)
      .map(String),
  );

  const refereeTracks = new Set(
    people
      .filter((d) => d.role === "referee")
      .map((d) => d.track_id)
      .filter((id): id is TeamId => id !== null)
      .map(String),
  );

  const goalkeeperTracks = new Set(
    people
      .filter((d) => d.role === "goalkeeper")
      .map((d) => d.track_id)
      .filter((id): id is TeamId => id !== null)
      .map(String),
  );

  const unassignedPitchDetections = eligiblePlayers.filter(
    (d) => d.team_id === null,
  ).length;

  const unassignedPitchTracks = new Set(
    eligiblePlayers
      .filter((d) => d.team_id === null && d.track_id !== null)
      .map((d) => String(d.track_id)),
  );

  const timeline: TimelinePoint[] = frames.map((frame) => ({
    frameIndex: frame.frame_index,
    frame: frame.frame,

    people: frame.detections.filter(isEligiblePlayer).length,

    objects: frame.detections.length,
  }));

  return {
    id: matchId,

    frameCount: frames.length,

    detectionsCount: allDetections.length,

    personDetections: people.length,

    onPitchPersonDetections: onPitchPeople.length,

    offPitchPersonDetections: people.filter((d) => d.on_pitch === false).length,

    uncertainPitchDetections: people.filter((d) => d.on_pitch === null).length,

    playersDetected: uniquePlayers ?? eligiblePlayers.length,

    uniquePlayers,

    totalBallDetections: allDetections.filter(
      (d) => d.class_name === "sports ball",
    ).length,

    averageObjectsPerFrame:
      frames.length > 0 ? allDetections.length / frames.length : 0,

    teamDistribution: buildTeamDistribution(frames),

    timeline,

    possession: buildPossessionAnalysis(
      frames,
      data.processingMetadata?.target_fps ?? null,
    ),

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
