export type TeamId = string | number;

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
  track_id: TeamId | null;
  team_id: TeamId | null;
  team_confidence: number | null;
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
  players: number;
  objects: number;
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
}

export interface MatchSummary {
  id: string;
  frameCount: number;
  detectionsCount: number;
  personDetections: number;
  playersDetected: number;
  uniquePlayers: number | null;
  totalBallDetections: number;
  averageObjectsPerFrame: number;
  teamDistribution: DistributionItem[];
  timeline: TimelinePoint[];
  videoMetadata: VideoMetadata | null;
  processingMetadata: ProcessingMetadata | null;
}

export interface MatchResponse {
  summary: MatchSummary;
  frame: FrameData;
  frameIndex: number;
}

export type FrameView = "original" | "detection" | "tracking" | "team";
