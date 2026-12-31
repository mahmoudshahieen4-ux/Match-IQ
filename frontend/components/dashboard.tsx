"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  Activity,
  ChevronDown,
  CircleHelp,
  CircleUserRound,
  FileVideo,
  Goal,
  LoaderCircle,
  Search,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import Image from "next/image";
import AnalyticsCharts from "@/components/analytics-charts";
import FrameViewer from "@/components/frame-viewer";
import KpiCards from "@/components/kpi-cards";
import MatchInsights from "@/components/match-insights";
import brandLogo from "@/logo/jpeg.png";
import type { AnalysisJob, FrameView, MatchResponse } from "@/lib/types";

export default function Dashboard() {
  const [matches, setMatches] = useState<string[]>([]);
  const [matchId, setMatchId] = useState("");
  const [frameIndex, setFrameIndex] = useState(0);
  const [search, setSearch] = useState("");
  const [matchPickerOpen, setMatchPickerOpen] = useState(false);
  const [view, setView] = useState<FrameView>("detection");
  const [data, setData] = useState<MatchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [analysisJob, setAnalysisJob] = useState<AnalysisJob | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/matches", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("تعذّر تحميل قائمة المباريات");
        return (await response.json()) as {
          matches: Array<{ id: string; frameCount: number; available: boolean }>;
        };
      })
      .then((result) => {
        const available = result.matches.map((match) => match.id);
        setMatches(available);
        setMatchId((current) => current && available.includes(current) ? current : available[0] ?? "");
      })
      .catch((reason: unknown) => {
        if (reason instanceof Error && reason.name !== "AbortError") {
          setError(reason.message);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!matchId) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);
    fetch(`/api/matches/${matchId}?frame=${frameIndex}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          const result = (await response.json()) as { error?: string };
          throw new Error(result.error ?? "تعذّر تحميل بيانات المباراة");
        }
        return (await response.json()) as MatchResponse;
      })
      .then((result) => {
        setData(result);
        setFrameIndex(result.frameIndex);
      })
      .catch((reason: unknown) => {
        if (reason instanceof Error && reason.name !== "AbortError") {
          setError(reason.message);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [matchId, frameIndex]);

  useEffect(() => {
    const jobId = analysisJob?.id;
    const jobStatus = analysisJob?.status;
    if (
      !jobId ||
      (jobStatus !== "queued" && jobStatus !== "running")
    ) {
      return;
    }

    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const pollJob = async () => {
      try {
        const response = await fetch(
          `/api/matches/upload/${jobId}`,
          { signal: controller.signal },
        );
        if (!response.ok) {
          const result = (await response.json()) as { error?: string };
          throw new Error(result.error ?? "تعذّر قراءة حالة التحليل");
        }
        const result = (await response.json()) as { job: AnalysisJob };
        if (result.job.status === "completed") {
          const matchesResponse = await fetch("/api/matches", {
            signal: controller.signal,
          });
          if (!matchesResponse.ok) {
            throw new Error("اكتمل التحليل، لكن تعذّر تحديث قائمة المباريات");
          }
          const matchesResult = (await matchesResponse.json()) as {
            matches: Array<{ id: string; frameCount: number; available: boolean }>;
          };
          setAnalysisJob(result.job);
          setMatches(matchesResult.matches.map((match) => match.id));
          setData(null);
          setLoading(true);
          setMatchId(result.job.matchId);
          setFrameIndex(0);
        } else if (result.job.status === "failed") {
          setAnalysisJob(result.job);
          setUploadError(result.job.error ?? "فشل تحليل الفيديو");
        } else {
          setAnalysisJob(result.job);
          timer = setTimeout(pollJob, 2500);
        }
      } catch (reason: unknown) {
        if (reason instanceof Error && reason.name !== "AbortError") {
          setUploadError(reason.message);
        }
      }
    };

    timer = setTimeout(pollJob, 1500);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [analysisJob?.id, analysisJob?.status]);

  async function handleVideoUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const formElement = event.currentTarget;
    if (!uploadFile) {
      setUploadError("اختر ملف فيديو أولاً");
      return;
    }

    setUploading(true);
    setUploadError(null);
    setAnalysisJob(null);
    try {
      const form = new FormData();
      form.append("video", uploadFile);
      const response = await fetch("/api/matches/upload", {
        method: "POST",
        body: form,
      });
      const result = (await response.json()) as {
        job?: AnalysisJob;
        error?: string;
      };
      if (!response.ok || !result.job) {
        throw new Error(result.error ?? "تعذّر رفع الفيديو");
      }
      setAnalysisJob(result.job);
      setUploadFile(null);
      formElement.reset();
    } catch (reason: unknown) {
      setUploadError(
        reason instanceof Error ? reason.message : "تعذّر رفع الفيديو",
      );
    } finally {
      setUploading(false);
    }
  }

  const filteredMatches = useMemo(
    () => matches.filter((match) => match.toLowerCase().includes(search.trim().toLowerCase())),
    [matches, search],
  );
  const pitchFilterMetadata = data?.summary.processingMetadata?.pitch_filter;
  const touchlineVisibleDetections =
    typeof pitchFilterMetadata?.touchline_visible_detections === "number"
      ? pitchFilterMetadata.touchline_visible_detections
      : null;
  const grassFallbackDetections =
    typeof pitchFilterMetadata?.grass_fallback_detections === "number"
      ? pitchFilterMetadata.grass_fallback_detections
      : null;

  const selectMatch = (id: string) => {
    setMatchId(id);
    setFrameIndex(0);
    setMatchPickerOpen(false);
    setSearch("");
  };

  return (
    <div className="dashboard-shell" dir="rtl">
      <aside className="sidebar sticky border-l border-white/[0.06] bg-[#0b1118]/90 px-4 py-5 lg:px-5">
        <div className="flex items-center gap-3 px-1">
          <div className="relative h-12 w-12 shrink-0 overflow-hidden rounded-xl bg-[#0b1118]">
            <Image
              src={brandLogo}
              alt="شعار MatchIQ"
              width={104}
              height={104}
              priority
              className="absolute left-1/2 top-1/2 h-[104px] w-[104px] max-w-none -translate-x-1/2 -translate-y-1/2 object-contain"
            />
          </div>
          <div>
            <p className="text-[15px] font-bold tracking-wide text-white">
              MATCH<span className="text-accent">IQ</span>
            </p>
            <p className="mt-0.5 text-[10px] tracking-wide text-slate-500">
              FOOTBALL INTELLIGENCE
            </p>
          </div>
        </div>

        <div className="mt-9">
          <p className="mb-3 px-2 text-[10px] font-semibold tracking-wider text-slate-500">
            مساحة العمل
          </p>
          <div className="flex items-center gap-3 rounded-xl border border-accent/15 bg-accent/[0.06] px-3 py-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent/10 text-accent">
              <Activity size={16} />
            </div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium text-slate-100">
                تحليل المباريات
              </p>
              <p className="mt-1 text-[10px] text-slate-500">Computer Vision</p>
            </div>
            <span className="h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_8px_#b7f36b]" />
          </div>
        </div>

        <form
          onSubmit={handleVideoUpload}
          className="mt-6 rounded-xl border border-accent/15 bg-accent/[0.035] p-3.5"
        >
          <div className="mb-3 flex items-center gap-2 text-slate-200">
            <FileVideo size={15} className="text-accent" />
            <span className="text-[11px] font-medium">تحليل فيديو جديد</span>
          </div>
          <label
            htmlFor="match-video-upload"
            className="flex cursor-pointer items-center gap-2 rounded-lg border border-dashed border-white/[0.12] bg-black/10 px-3 py-2.5 text-[10px] text-slate-400 hover:border-accent/40"
          >
            <Upload size={14} className="shrink-0 text-slate-500" />
            <span className="min-w-0 flex-1 truncate">
              {uploadFile?.name ?? "اختر ملف فيديو"}
            </span>
            <input
              id="match-video-upload"
              type="file"
              accept=".mp4,.m4v,.mov,.avi,.mkv,.webm,video/*"
              className="sr-only"
              onChange={(event) => {
                setUploadFile(event.target.files?.[0] ?? null);
                setUploadError(null);
              }}
            />
          </label>
          <button
            type="submit"
            disabled={!uploadFile || uploading || analysisJob?.status === "running"}
            className="mt-2.5 flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-3 py-2 text-[11px] font-semibold text-[#10170b] transition hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {uploading || analysisJob?.status === "running" ? (
              <LoaderCircle size={14} className="animate-spin" />
            ) : (
              <Sparkles size={14} />
            )}
            {uploading
              ? "جارٍ رفع الفيديو..."
              : analysisJob?.status === "running"
                ? "جارٍ تحليل الفيديو..."
                : "رفع وبدء التحليل"}
          </button>
          {analysisJob?.status === "completed" && (
            <p className="mt-2 text-[10px] text-accent">
              اكتمل التحليل وتم فتح المباراة الجديدة.
            </p>
          )}
          {uploadError && (
            <p role="alert" className="mt-2 text-[10px] leading-5 text-rose-300">
              {uploadError}
            </p>
          )}
          <p className="mt-2 text-[9px] leading-4 text-slate-600">
            MP4 أو MOV أو AVI أو MKV أو WebM · حتى 500 ميغابايت
          </p>
        </form>

        <div className="mt-8">
          <div className="mb-3 flex items-center justify-between px-2">
            <p className="text-[10px] font-semibold tracking-wider text-slate-500">
              المباريات
            </p>
            <span className="rounded-md bg-white/[0.06] px-1.5 py-0.5 text-[10px] text-slate-400">
              {matches.length}
            </span>
          </div>
          <div className="relative">
            <Search
              size={14}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500"
            />
            <input
              value={search}
              onChange={(event) => {
                setSearch(event.target.value);
                setMatchPickerOpen(true);
              }}
              onFocus={() => setMatchPickerOpen(true)}
              placeholder="ابحث عن مباراة..."
              className="w-full rounded-xl border border-white/[0.07] bg-[#080e14] py-2.5 pr-9 pl-3 text-xs text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-accent/40"
            />
          </div>
          <div className="mt-2 max-h-[min(44vh,440px)] space-y-1 overflow-y-auto pr-0.5">
            {(search || matchPickerOpen ? filteredMatches : matches).map(
              (match, index) => {
                const active = match === matchId;
                return (
                  <button
                    type="button"
                    key={match}
                    onClick={() => selectMatch(match)}
                    className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-right transition ${active ? "bg-white/[0.08] text-white" : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-200"}`}
                  >
                    <span
                      className={`flex h-7 w-7 items-center justify-center rounded-lg text-[10px] font-semibold ${active ? "bg-accent/15 text-accent" : "bg-white/[0.04] text-slate-500"}`}
                    >
                      {(index + 1).toString().padStart(2, "0")}
                    </span>
                    <span className="flex-1 font-mono text-[11px]" dir="ltr">
                      {match}
                    </span>
                    {active && (
                      <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                    )}
                  </button>
                );
              },
            )}
            {filteredMatches.length === 0 && (
              <p className="px-3 py-5 text-center text-xs text-slate-500">
                لا توجد مباراة بهذا الاسم
              </p>
            )}
          </div>
        </div>

        <div className="mt-8 rounded-xl border border-white/[0.06] bg-white/[0.025] p-3.5">
          <div className="flex items-center gap-2 text-slate-300">
            <Sparkles size={14} className="text-accent" />
            <span className="text-[11px] font-medium">
              تحليلات الذكاء الاصطناعي
            </span>
          </div>
          <p className="mt-2 text-[10px] leading-5 text-slate-500">
            استعرض نتائج الكشف والتتبع والتصنيف المحفوظة لكل مباراة.
          </p>
        </div>

        <div className="mt-8 flex items-center gap-2 px-2 text-[10px] text-slate-600">
          <ShieldCheck size={13} /> معالجة محلية للفيديوهات المرفوعة
        </div>
      </aside>

      <main className="dashboard-main px-4 py-5 sm:px-6 lg:px-8 lg:py-7">
        <header className="mb-7 flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="mb-2 flex items-center gap-2 text-[10px] text-slate-500">
              <span>التحليلات</span>
              <ChevronDown size={11} className="-rotate-90" />
              <span className="text-slate-300">نظرة عامة</span>
            </div>
            <h1 className="text-xl font-semibold tracking-tight text-white sm:text-2xl">
              مركز تحليل المباراة
            </h1>
            <p className="mt-1.5 text-xs text-muted">
              لوحة الأداء وتتبع الكائنات المدعومة بالرؤية الحاسوبية
            </p>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-full border border-white/[0.07] bg-white/[0.025] px-3 py-2 sm:flex">
              <span className="h-1.5 w-1.5 rounded-full bg-accent" />
              <span className="text-[10px] text-slate-400">
                بيانات معالجة محفوظة
              </span>
            </div>
            <button
              type="button"
              className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/[0.07] text-slate-400 hover:bg-white/[0.05]"
              aria-label="مساعدة"
            >
              <CircleHelp size={17} />
            </button>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#17212c] text-slate-300">
              <CircleUserRound size={18} />
            </div>
          </div>
        </header>

        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.07] bg-[#0c131b] px-4 py-3.5">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#17212c] text-slate-300">
              <Goal size={17} />
            </span>
            <div>
              <p className="text-[10px] text-muted">المباراة المحددة</p>
              <p
                className="mt-0.5 font-mono text-sm font-medium text-white"
                dir="ltr"
              >
                {matchId}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-[10px] text-slate-500">
            <span className="rounded-full border border-white/[0.07] px-2.5 py-1.5">
              {data?.summary.processingMetadata?.detector ?? "الكشف"}
              {data?.summary.processingMetadata?.tracker
                ? ` · ${data.summary.processingMetadata.tracker}`
                : ""}
            </span>
            <span className="rounded-full border border-white/[0.07] px-2.5 py-1.5">
              {matches.length} مباراة متاحة
            </span>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mb-4 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] px-4 py-3 text-sm text-rose-200"
          >
            {error}
          </div>
        )}

        {loading && !data ? (
          <div className="grid min-h-[360px] place-items-center rounded-2xl border border-white/[0.06] bg-surface text-sm text-muted">
            جارٍ تحميل بيانات المباراة...
          </div>
        ) : data ? (
          <div
            className={`space-y-5 transition-opacity ${loading ? "opacity-55" : "opacity-100"}`}
          >
            <KpiCards summary={data.summary} />
            {data.summary.videoMetadata && (
              <div className="flex flex-wrap gap-x-5 gap-y-2 rounded-xl border border-white/[0.06] bg-[#0c131b] px-4 py-3 text-[11px] text-slate-400">
                <span>
                  الفيديو:{" "}
                  <bdi dir="ltr">
                    {data.summary.videoMetadata.width ?? "—"}×
                    {data.summary.videoMetadata.height ?? "—"}
                  </bdi>
                </span>
                <span>
                  المعدل الأصلي:{" "}
                  <bdi dir="ltr">
                    {data.summary.videoMetadata.fps?.toFixed(2) ?? "—"} FPS
                  </bdi>
                </span>
                <span>
                  المدة:{" "}
                  <bdi dir="ltr">
                    {data.summary.videoMetadata.duration?.toFixed(1) ?? "—"} s
                  </bdi>
                </span>
                <span>
                  معدل أخذ العينات:{" "}
                  <bdi dir="ltr">
                    {data.summary.processingMetadata?.target_fps ?? "—"} FPS
                  </bdi>
                </span>
                {data.summary.processingMetadata?.pipeline_version && (
                  <span>
                    نسخة التحليل:{" "}
                    <bdi dir="ltr">
                      {data.summary.processingMetadata.pipeline_version}
                    </bdi>
                  </span>
                )}
                {touchlineVisibleDetections !== null &&
                  grassFallbackDetections !== null && (
                    <span>
                      خط الملعب:{" "}
                      {touchlineVisibleDetections.toLocaleString("ar")} معتمد
                      على الخط · {grassFallbackDetections.toLocaleString("ar")}{" "}
                      معتمد على العشب
                    </span>
                  )}
                {data.summary.processingMetadata?.processing_finished_at && (
                  <span>
                    آخر معالجة:{" "}
                    <bdi dir="ltr">
                      {new Date(
                        data.summary.processingMetadata.processing_finished_at,
                      ).toLocaleString("ar")}
                    </bdi>
                  </span>
                )}
              </div>
            )}
            <div className="flex flex-wrap gap-x-5 gap-y-2 rounded-xl border border-white/[0.06] bg-[#0c131b] px-4 py-3 text-[11px] text-slate-400">
              <span>
                داخل الملعب:{" "}
                {data.summary.onPitchPersonDetections.toLocaleString("ar")} رصد
              </span>
              <span>
                خارج الملعب:{" "}
                {data.summary.offPitchPersonDetections.toLocaleString("ar")} رصد
              </span>
              <span>حكام: {data.summary.refereeTracks ?? 0}</span>
              <span>حراس مرمى: {data.summary.goalkeeperTracks ?? 0}</span>
              {data.summary.unknownPitchTracks ? (
                <span className="text-amber-200">
                  حالة الملعب غير محسومة:{" "}
                  {data.summary.unknownPitchTracks.toLocaleString("ar")} معرّف
                </span>
              ) : null}
              {data.summary.uncertainPitchDetections > 0 && (
                <span className="text-amber-200">
                  رصدات غير محسومة:{" "}
                  {data.summary.uncertainPitchDetections.toLocaleString("ar")}
                </span>
              )}
            </div>
            {data.summary.unassignedPitchDetections > 0 ? (
              <div
                role="alert"
                className="rounded-xl border border-rose-300/20 bg-rose-300/[0.05] px-4 py-3 text-xs leading-5 text-rose-100"
              >
                توجد{" "}
                {data.summary.unassignedPitchTracks?.toLocaleString("ar") ?? 0}{" "}
                معرّفات و
                {data.summary.unassignedPitchDetections.toLocaleString("ar")}{" "}
                رصدات داخل الملعب بلا فريق أو دور. لن تُحسب ضمن أعداد اللاعبين
                أو توزيع الفريقين.
              </div>
            ) : null}
            <AnalyticsCharts
              teamDistribution={data.summary.teamDistribution}
              timeline={data.summary.timeline}
            />
            <MatchInsights possession={data.summary.possession} />
            {data.summary.uniquePlayers === null && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-300/10 bg-amber-300/[0.04] px-4 py-3 text-[11px] leading-5 text-amber-100/70">
                <CircleHelp
                  size={14}
                  className="mt-0.5 shrink-0 text-amber-300"
                />
                توجد رصدات داخل الملعب بلا معرّف تتبع؛ يعرض المؤشر عدد الرصدات
                بدلًا من عدد الأشخاص الفريدين.
              </div>
            )}
            <FrameViewer
              matchId={matchId}
              frame={data.frame}
              frameIndex={data.frameIndex}
              frameCount={data.summary.frameCount}
              view={view}
              onViewChange={setView}
              onFrameChange={setFrameIndex}
            />
            <footer className="flex flex-wrap justify-between gap-2 px-1 pb-2 text-[10px] text-slate-600">
              <span>MatchIQ · منصة تحليل الأداء الكروي</span>
              <span>
                مصدر البيانات: outputs/matches · frames ·
                team_classification/visualization
              </span>
            </footer>
          </div>
        ) : (
          <div className="grid min-h-[300px] place-items-center rounded-2xl border border-white/[0.06] bg-surface px-5 text-center text-sm text-muted">
            لا توجد بيانات قابلة للعرض لهذه المباراة. شغّل خط التحليل أو تحقق من
            ملفات النتائج.
          </div>
        )}
      </main>
    </div>
  );
}
