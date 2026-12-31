import { AlertCircle, Clock3, Footprints, Lightbulb } from "lucide-react";
import type { MatchMoment, PossessionAnalysis, TeamId } from "@/lib/types";

interface MatchInsightsProps {
  possession: PossessionAnalysis;
}

const TEAM_COLORS = ["#b7f36b", "#60a5fa", "#f7b955", "#bd91ff"];

function teamColor(teamId: TeamId): string {
  const numericId = Number(teamId);
  return Number.isInteger(numericId) && numericId >= 0
    ? TEAM_COLORS[numericId % TEAM_COLORS.length]
    : TEAM_COLORS[0];
}

function formatTime(timestamp: number | null, frameIndex: number): string {
  if (timestamp === null || !Number.isFinite(timestamp)) {
    return `إطار ${(frameIndex + 1).toLocaleString("ar")}`;
  }
  const seconds = Math.floor(timestamp);
  return `${Math.floor(seconds / 60)
    .toString()
    .padStart(2, "0")}:${(seconds % 60).toString().padStart(2, "0")}`;
}

function formatDuration(seconds: number, frames: number): string {
  if (seconds <= 0) return `${frames.toLocaleString("ar")} إطار`;
  if (seconds < 60) return `${seconds.toLocaleString("ar")} ث`;
  const wholeSeconds = Math.floor(seconds);
  return `${Math.floor(wholeSeconds / 60)
    .toString()
    .padStart(2, "0")}:${(wholeSeconds % 60).toString().padStart(2, "0")}`;
}

function MomentRow({ moment }: { moment: MatchMoment }) {
  return (
    <li className="flex gap-3 border-b border-white/[0.05] py-3 last:border-0">
      <span className="shrink-0 rounded-lg bg-white/[0.05] px-2 py-1 font-mono text-[10px] text-slate-400" dir="ltr">
        {formatTime(moment.timestamp, moment.frameIndex)}
      </span>
      <div className="min-w-0">
        <p className="text-xs font-medium text-slate-200">{moment.title}</p>
        <p className="mt-1 text-[10px] leading-5 text-slate-500">{moment.detail}</p>
      </div>
    </li>
  );
}

export default function MatchInsights({ possession }: MatchInsightsProps) {
  const hasPossession = possession.controlledBallFrames > 0;

  return (
    <section className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-2">
        <article className="rounded-2xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-4 flex items-center gap-2">
            <Footprints size={16} className="text-accent" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">تقدير الاستحواذ على الكرة</h2>
              <p className="mt-1 text-[10px] text-slate-500">تقدير تقريبي بحسب قرب الكرة من أقرب لاعب مصنف</p>
            </div>
          </div>

          {hasPossession ? (
            <>
              <div className="space-y-4">
                {possession.teams.map((team) => (
                  <div key={String(team.teamId)}>
                    <div className="mb-2 flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-200">الفريق {team.teamId}</span>
                      <span className="font-mono text-slate-300" dir="ltr">
                        {team.percentage.toLocaleString("ar", { maximumFractionDigits: 1 })}%
                        <span className="mr-2 text-slate-500">
                          {formatDuration(team.seconds, team.frames)}
                        </span>
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${team.percentage}%`,
                          backgroundColor: teamColor(team.teamId),
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              <p className="mt-4 text-[10px] text-slate-500">
                أُسندت {possession.controlledBallFrames.toLocaleString("ar")} من{" "}
                {possession.observedBallFrames.toLocaleString("ar")} رصدات الكرة؛ ظهرت الكرة في{" "}
                {possession.observedBallFrames.toLocaleString("ar")} من أصل{" "}
                {possession.analyzedFrameCount.toLocaleString("ar")} إطاراً.
                {" "}النسبة تقديرية وليست قياساً مؤكداً للاستحواذ.
              </p>
            </>
          ) : (
            <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-3 text-xs leading-6 text-amber-100/75">
              <AlertCircle size={15} className="mb-1 inline text-amber-300" />{" "}
              لا تتوفر رصدات كافية للكرة أو للاعبين المصنفين لحساب تقدير الاستحواذ.
            </div>
          )}
        </article>

        <article className="rounded-2xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-4 flex items-center gap-2">
            <Clock3 size={16} className="text-sky-300" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">أقرب اللاعبين للكرة (تقديري)</h2>
              <p className="mt-1 text-[10px] text-slate-500">الوقت المقدّر قرب الكرة، مجمّعاً حسب معرّف التتبع</p>
            </div>
          </div>
          {hasPossession && possession.topPlayers.length > 0 ? (
            <ol className="space-y-1">
              {possession.topPlayers.map((player, index) => (
                <li
                  key={`${player.teamId}:${player.trackId}`}
                  className="flex items-center gap-3 rounded-lg px-2 py-2 hover:bg-white/[0.025]"
                >
                  <span className="grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-white/[0.05] font-mono text-[10px] text-slate-400">
                    {index + 1}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-xs text-slate-200">
                      لاعب {player.trackId}
                    </span>
                    <span className="text-[10px] text-slate-500">الفريق {player.teamId}</span>
                  </span>
                  <span className="shrink-0 text-left">
                    <span className="block font-mono text-xs text-slate-200" dir="ltr">
                      {player.percentage.toLocaleString("ar", { maximumFractionDigits: 1 })}%
                    </span>
                    <span className="text-[10px] text-slate-500">
                      {formatDuration(player.seconds, player.frames)}
                    </span>
                  </span>
                </li>
              ))}
            </ol>
          ) : (
            <p className="py-5 text-center text-xs text-slate-500">لا توجد بيانات كافية لتقدير قرب اللاعبين من الكرة.</p>
          )}
        </article>
      </div>

      <article className="rounded-2xl border border-white/[0.07] bg-surface p-5">
        <div className="mb-2 flex items-center gap-2">
          <Lightbulb size={16} className="text-amber-300" />
          <h2 className="text-sm font-semibold text-slate-100">لحظات بارزة من بيانات التتبع</h2>
        </div>
        <p className="mb-2 text-[10px] leading-5 text-slate-500">
          تعرض تغيّر الفريق الأقرب للكرة وذروات الرصد فقط؛ النموذج الحالي لا يحدد الأهداف أو التسديدات تلقائياً.
        </p>
        {possession.moments.length > 0 ? (
          <ol>
            {possession.moments.map((moment, index) => (
              <MomentRow key={`${moment.kind}:${moment.frameIndex}:${index}`} moment={moment} />
            ))}
          </ol>
        ) : (
          <p className="py-4 text-center text-xs text-slate-500">
            لا توجد لحظات موثوقة كافية في البيانات الحالية.
          </p>
        )}
      </article>
    </section>
  );
}
