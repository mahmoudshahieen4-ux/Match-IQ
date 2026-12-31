export type TeamId = string | number;

export type DetectionRole =
  | "player"
  | "outfield_player"
  | "goalkeeper"
  | "referee"
  | "out_of_pitch_person"
  | "sports_ball"
  | "unknown";

export type Point = [number, number];

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;

  // [x1, y1, x2, y2]
  bbox: [number, number, number, number];

  track_id: TeamId | null;
  team_id: TeamId | null;
  team_confidence: number | null;

  role?: DetectionRole;

  is_out_of_pitch?: boolean;
  on_pitch?: boolean | null;
}

export interface FrameData {
  frame_index: number;
  source_frame_index: number | null;
  timestamp: number | null;
  frame: string;
  detections: Detection[];
}

export interface TimelinePoint {
  frameIndex: number;
  frame: string;
  people: number;
  objects: number;
}

export interface TeamPossession {
  teamId: TeamId;
  seconds: number;
  percentage: number;
  frames: number;
}

export interface PlayerPossession {
  trackId: TeamId;
  teamId: TeamId;
  seconds: number;
  percentage: number;
  frames: number;
}

export interface MatchMoment {
  kind: "possession_change" | "activity_peak";
  frameIndex: number;
  timestamp: number | null;
  title: string;
  detail: string;
}

export interface PossessionAnalysis {
  teams: TeamPossession[];
  topPlayers: PlayerPossession[];
  moments: MatchMoment[];
  controlledSeconds: number;
  analyzedFrameCount: number;
  observedBallFrames: number;
  controlledBallFrames: number;
  ballTrackingCoverage: number;
}

export type AnalysisJobStatus = "queued" | "running" | "completed" | "failed";

export interface AnalysisJob {
  id: string;
  matchId: string;
  status: AnalysisJobStatus;
  fileName: string;
  createdAt: string;
  updatedAt: string;
  error?: string;
}

export interface DistributionItem {
  name: string;
  count: number;
  color: string;
}

export interface VideoMetadata {
  fps: number | null;
  width: number | null;
  height: number | null;
  duration: number | null;
}

export interface ProcessingMetadata {
  target_fps: number | null;
  frame_width: number | null;
  frame_height: number | null;

  detector: string | null;
  tracker: string | null;
  team_classifier: string | null;

  processing_started_at?: string | null;
  processing_finished_at?: string | null;

  detector_weights?: string | null;
  tracker_config?: string | null;
  team_feature_model?: string | null;
  pipeline_version?: string | null;

  pitch_top_ratio?: number | null;

  // نقاط حدود الملعب بإحداثيات البكسل في الصورة.
  pitch_polygon?: Point[];

  pitch_filter?: Record<string, unknown>;
}

export interface MatchSummary {
  id: string;
  frameCount: number;
  detectionsCount: number;
  personDetections: number;

  onPitchPersonDetections: number;
  offPitchPersonDetections: number;
  uncertainPitchDetections: number;

  playersDetected: number;
  uniquePlayers: number | null;

  totalBallDetections: number;
  averageObjectsPerFrame: number;

  teamDistribution: DistributionItem[];
  timeline: TimelinePoint[];
  possession: PossessionAnalysis;

  videoMetadata: VideoMetadata | null;
  processingMetadata: ProcessingMetadata | null;

  refereeTracks?: number;
  goalkeeperTracks?: number;
  unknownPitchTracks?: number;

  unassignedPitchTracks?: number;
  unassignedPitchDetections: number;
}

export interface MatchResponse {
  summary: MatchSummary;
  frame: FrameData;
  frameIndex: number;
}

export type FrameView = "original" | "detection" | "tracking" | "team";
