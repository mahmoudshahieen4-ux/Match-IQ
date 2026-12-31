"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Clapperboard,
  Crosshair,
  Image as ImageIcon,
  ScanEye,
} from "lucide-react";
import Image from "next/image";
import type { FrameData, FrameView } from "@/lib/types";

interface FrameViewerProps {
  matchId: string;
  frame: FrameData;
  frameIndex: number;
  frameCount: number;
  view: FrameView;
  onViewChange: (view: FrameView) => void;
  onFrameChange: (index: number) => void;
}

export default function FrameViewer({
  matchId,
  frame,
  frameIndex,
  frameCount,
  view,
  onViewChange,
  onFrameChange,
}: FrameViewerProps) {
  const [imageFailed, setImageFailed] = useState(false);
  const peopleCount = frame.detections.filter(
    (item) => item.class_name === "person",
  ).length;
  const onPitchCount = frame.detections.filter(
    (item) => item.class_name === "person" && item.on_pitch === true,
  ).length;
  const outOfPitchCount = frame.detections.filter(
    (item) => item.class_name === "person" && item.is_out_of_pitch === true,
  ).length;
  const uncertainPitchCount = frame.detections.filter(
    (item) => item.class_name === "person" && item.on_pitch === null,
  ).length;
  const imageUrl = `/api/matches/${matchId}/frames/${encodeURIComponent(frame.frame)}?view=${view}`;
  const viewOptions = [
    { id: "original", label: "الأصلية", icon: ImageIcon },
    { id: "detection", label: "الكشف", icon: ScanEye },
    { id: "tracking", label: "التتبع", icon: Activity },
    { id: "team", label: "الفِرق", icon: Crosshair },
  ] satisfies Array<{ id: FrameView; label: string; icon: typeof ImageIcon }>;
  useEffect(() => setImageFailed(false), [imageUrl]);
  const timeLabel =
    frame.timestamp === null
      ? "التوقيت غير متاح"
      : `${Math.floor(frame.timestamp / 60)
          .toString()
          .padStart(2, "0")}:${Math.floor(frame.timestamp % 60)
          .toString()
          .padStart(2, "0")}`;

  return (
    <section className="grid grid-cols-1 gap-4 2xl:grid-cols-[minmax(0,1fr)_320px]">
      <article className="min-w-0 overflow-hidden rounded-2xl border border-white/[0.07] bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-4 py-3.5 sm:px-5">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-accent/10 text-accent">
              <ScanEye size={18} />
            </span>
            <div>
              <h2 className="text-sm font-semibold">عارض الفريمات</h2>
              <p className="mt-0.5 text-[11px] text-muted">
                استكشف الإطارات ونتائج الكشف
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.07] bg-[#090f16] p-1">
            <a
              href={`/api/matches/${matchId}/video`}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-[11px] text-muted transition hover:bg-white/[0.06] hover:text-white"
            >
              <Clapperboard size={13} /> الفيديو
            </a>
            {viewOptions.map(({ id, label, icon: ViewIcon }) => (
              <button
                type="button"
                key={id}
                onClick={() => onViewChange(id)}
                aria-pressed={view === id}
                className={`flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-[11px] transition ${view === id ? "bg-white/10 text-white" : "text-muted hover:text-white"}`}
              >
                <ViewIcon size={13} /> {label}
              </button>
            ))}
          </div>
        </div>

        <div className="soft-grid relative flex min-h-[260px] items-center justify-center bg-[#070b10] p-3 sm:min-h-[380px] sm:p-5">
          <div className="relative h-[min(60vh,560px)] min-h-[220px] w-full">
            {imageFailed ? (
              <div
                role="status"
                className="grid h-full place-items-center rounded-lg border border-white/[0.06] text-sm text-slate-500"
              >
                صورة الفريم غير متاحة
              </div>
            ) : (
              <Image
                key={imageUrl}
                src={imageUrl}
                alt={`الفريم ${frameIndex + 1} من ${matchId}`}
                fill
                sizes="(max-width: 1280px) 100vw, 70vw"
                className="rounded-lg object-contain"
                onError={() => setImageFailed(true)}
              />
            )}
          </div>
          <div className="absolute bottom-5 right-5 rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-[10px] text-slate-200 backdrop-blur">
            {viewOptions.find((option) => option.id === view)?.label}
          </div>
          <div className="absolute bottom-5 left-5 rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-[10px] text-slate-200 backdrop-blur">
            {peopleCount.toLocaleString("ar")} أشخاص ·{" "}
            {onPitchCount.toLocaleString("ar")} داخل الملعب ·{" "}
            {outOfPitchCount.toLocaleString("ar")} خارج الملعب
            {uncertainPitchCount > 0
              ? ` · ${uncertainPitchCount.toLocaleString("ar")} غير محسوم`
              : ""}
          </div>
        </div>

        <div className="border-t border-white/[0.06] px-4 py-4 sm:px-5">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-medium text-slate-200">
              الفريم{" "}
              <span className="text-accent">
                {(frameIndex + 1).toLocaleString("ar")}
              </span>
              <span className="text-slate-500">
                {" "}
                / {frameCount.toLocaleString("ar")}
              </span>
            </span>
            <span className="font-mono text-[10px] text-muted" dir="ltr">
              {frame.frame}
            </span>
          </div>
          <p className="mb-3 text-[10px] text-slate-500">
            وقت الفيديو: {timeLabel}
          </p>
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="الفريم السابق"
              disabled={frameIndex <= 0}
              onClick={() => onFrameChange(frameIndex - 1)}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] text-slate-300 transition hover:bg-white/[0.06] disabled:cursor-not-allowed disabled:opacity-30"
            >
              <ChevronRight size={17} />
            </button>
            <input
              aria-label="اختيار رقم الفريم"
              className="range-input h-1.5 w-full cursor-pointer appearance-none rounded-full bg-white/10"
              type="range"
              min={0}
              max={Math.max(frameCount - 1, 0)}
              value={frameIndex}
              onChange={(event) => onFrameChange(Number(event.target.value))}
            />
            <button
              type="button"
              aria-label="الفريم التالي"
              disabled={frameIndex >= frameCount - 1}
              onClick={() => onFrameChange(frameIndex + 1)}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] text-slate-300 transition hover:bg-white/[0.06] disabled:cursor-not-allowed disabled:opacity-30"
            >
              <ChevronLeft size={17} />
            </button>
          </div>
        </div>
      </article>

      <article className="min-w-0 overflow-hidden rounded-2xl border border-white/[0.07] bg-surface">
        <div className="flex items-center justify-between border-b border-white/[0.06] px-4 py-4">
          <div>
            <h2 className="text-sm font-semibold">تفاصيل الفريم</h2>
            <p className="mt-1 text-[11px] text-muted">
              بيانات الكشف كما وردت في JSON
            </p>
          </div>
          <span
            className="rounded-lg bg-white/[0.05] px-2 py-1 font-mono text-[10px] text-slate-400"
            dir="ltr"
          >
            {frame.detections.length} items
          </span>
        </div>
        <div className="max-h-[430px] overflow-auto">
          <table className="w-full text-right text-xs">
            <thead className="sticky top-0 bg-[#111923] text-[10px] text-muted">
              <tr>
                <th className="px-3 py-3 font-medium">الفئة</th>
                <th className="px-2 py-3 font-medium">ثقة الكشف</th>
                <th className="px-2 py-3 font-medium">المعرّف</th>
                <th className="px-2 py-3 font-medium">حالة الملعب</th>
                <th className="px-3 py-3 font-medium">التصنيف</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-white/[0.045]">
              {frame.detections.map((detection, index) => {
                const pitchStatus =
                  detection.on_pitch === true
                    ? "داخل الملعب"
                    : detection.on_pitch === false
                      ? "خارج الملعب"
                      : "غير محسوم";

                const classification =
                  detection.role === "referee"
                    ? "حكم"
                    : detection.role === "goalkeeper"
                      ? "حارس مرمى"
                      : detection.role === "unknown"
                        ? "غير معروف"
                        : detection.team_id === null
                          ? "غير مصنف"
                          : `الفريق ${detection.team_id}`;

                return (
                  <tr
                    key={`${detection.track_id ?? "d"}-${index}`}
                    className="text-slate-300"
                  >
                    <td className="px-3 py-3">
                      {detection.class_name === "sports ball"
                        ? "كرة"
                        : detection.class_name === "person"
                          ? "شخص"
                          : detection.class_name}
                    </td>

                    <td className="px-2 py-3 font-mono text-[10px]" dir="ltr">
                      {(detection.confidence * 100).toFixed(1)}%
                    </td>

                    <td
                      className="px-2 py-3 font-mono text-[10px] text-slate-500"
                      dir="ltr"
                    >
                      {detection.track_id ?? "—"}
                    </td>

                    <td className="px-2 py-3 text-[10px]">
                      <span
                        className={
                          detection.on_pitch === true
                            ? "text-emerald-300"
                            : detection.on_pitch === false
                              ? "text-rose-300"
                              : "text-amber-300"
                        }
                      >
                        {pitchStatus}
                      </span>
                    </td>

                    <td className="px-3 py-3 text-[10px]">
                      <div>{classification}</div>

                      {detection.team_confidence !== null && (
                        <div className="mt-1 text-slate-500">
                          ثقة الفريق:{" "}
                          {(detection.team_confidence * 100).toFixed(1)}%
                        </div>
                      )}

                      {detection.role && (
                        <div className="mt-1 text-slate-500">
                          {detection.role}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}

              {frame.detections.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-4 py-10 text-center text-muted">
                    لا توجد اكتشافات في هذا الفريم
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="border-t border-white/[0.06] px-4 py-3 text-[10px] leading-5 text-slate-500">
          صندوق الإحاطة (bbox): [x1, y1, x2, y2] بوحدة البكسل
        </p>
      </article>
    </section>
  );
}
