import { Activity, CircleDot, Crosshair, Layers3 } from "lucide-react";
import type { MatchSummary } from "@/lib/types";

interface KpiCardsProps {
  summary: MatchSummary;
}

const numberFormat = new Intl.NumberFormat("ar");

export default function KpiCards({ summary }: KpiCardsProps) {
  const cards = [
    {
      label: "الفريمات المحللة",
      value: summary.frameCount,
      hint: "صورة ضمن التحليل",
      icon: Layers3,
      tint: "text-sky-300 bg-sky-300/10",
    },
    {
      label: summary.uniquePlayers === null ? "رصدات الأشخاص" : "لاعبون فريدون",
      value: summary.playersDetected,
      hint:
        summary.uniquePlayers === null
          ? "داخل الملعب فقط · توجد رصدات بلا معرّف تتبع"
          : "معرّفات الأشخاص داخل الملعب · دون الحكام",
      icon: Crosshair,
      tint: "text-accent bg-accent/10",
    },
    {
      label: "رصدات الكرة",
      value: summary.totalBallDetections,
      hint: `متوسط ${summary.averageObjectsPerFrame.toFixed(1)} اكتشاف / فريم`,
      icon: Activity,
      tint: "text-violet-300 bg-violet-300/10",
    },
    {
      label: "إجمالي الاكتشافات",
      value: summary.detectionsCount,
      hint: "كل الفئات المكتشفة",
      icon: CircleDot,
      tint: "text-amber-300 bg-amber-300/10",
    },
  ];

  return (
    <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 2xl:grid-cols-4">
      {cards.map(({ label, value, hint, icon: Icon, tint }) => (
        <article
          key={label}
          className="rounded-2xl border border-white/[0.07] bg-surface p-4 shadow-[0_12px_35px_rgba(0,0,0,0.12)]"
        >
          <div className="flex items-start justify-between">
            <div className={`rounded-xl p-2.5 ${tint}`}>
              <Icon size={18} />
            </div>
            <span className="rounded-full border border-white/[0.07] px-2 py-1 text-[10px] text-muted">
              مباشر من البيانات
            </span>
          </div>
          <p className="mb-1 mt-4 text-xs text-muted">{label}</p>
          <p className="text-2xl font-semibold tracking-tight text-white">
            {typeof value === "number" ? numberFormat.format(value) : value}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">{hint}</p>
        </article>
      ))}
    </section>
  );
}
