"use client";

import {
  Area,
  AreaChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DistributionItem, TimelinePoint } from "@/lib/types";

interface AnalyticsChartsProps {
  teamDistribution: DistributionItem[];
  timeline: TimelinePoint[];
}

const tooltipStyle = {
  backgroundColor: "#111a24",
  border: "1px solid rgba(255,255,255,.1)",
  borderRadius: 12,
  color: "#b7f36b",
  fontSize: 12,
  direction: "rtl" as const,
};

export default function AnalyticsCharts({
  teamDistribution,
  timeline,
}: AnalyticsChartsProps) {
  const everyFrame = timeline.filter((_, index) => index % Math.max(1, Math.ceil(timeline.length / 60)) === 0);
  const total = teamDistribution.reduce((sum, item) => sum + item.count, 0);

  return (
    <section className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.35fr)_minmax(300px,0.85fr)]">
      <article className="min-w-0 rounded-2xl border border-white/[0.07] bg-surface p-5">
        <div className="mb-5 flex items-start justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">الأشخاص داخل الملعب عبر المباراة</h2>
            <p className="mt-1 text-xs text-muted">عدد الأشخاص المصنفين داخل الملعب في كل فريم</p>
          </div>
          <span className="rounded-full bg-accent/10 px-2.5 py-1 text-[10px] text-accent">إطار زمني</span>
        </div>
        <div className="h-[225px] w-full" dir="ltr">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={everyFrame} margin={{ top: 8, right: 6, left: -18, bottom: 0 }}>
              <defs>
                <linearGradient id="playersGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#b7f36b" stopOpacity={0.28} />
                  <stop offset="100%" stopColor="#b7f36b" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="rgba(255,255,255,.06)" vertical={false} />
              <XAxis
                dataKey="frameIndex"
                tick={{ fill: "#718096", fontSize: 10 }}
                tickLine={false}
                axisLine={false}
                tickFormatter={(value: number) => `${value + 1}`}
                minTickGap={28}
              />
              <YAxis
                tick={{ fill: "#718096", fontSize: 10 }}
                tickLine={false}
                axisLine={false}
                allowDecimals={false}
              />
              <Tooltip
                contentStyle={tooltipStyle}
                labelStyle={{ color: "#b7f36b" }}
                itemStyle={{ color: "#b7f36b" }}
                formatter={(value) => [value, "رصدات"]}
                labelFormatter={(value) => `الفريم ${Number(value) + 1}`}
              />
              <Area
                type="monotone"
                dataKey="people"
                stroke="#b7f36b"
                strokeWidth={2}
                fill="url(#playersGradient)"
                activeDot={{ r: 4, fill: "#b7f36b", stroke: "#101720", strokeWidth: 2 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-2 flex items-center gap-2 text-[10px] text-slate-500">
          <span className="h-1.5 w-1.5 rounded-full bg-accent" />
          يتم عرض عينة زمنية متوازنة للحفاظ على وضوح الرسم
        </div>
      </article>

      <article className="rounded-2xl border border-white/[0.07] bg-surface p-5">
        <div className="mb-2">
          <h2 className="text-sm font-semibold text-slate-100">توزيع اللاعبين حسب الفريق</h2>
          <p className="mt-1 text-xs text-muted">عدد اللاعبين الفريدين وفق التصنيف المتاح</p>
        </div>
        <div className="relative mx-auto h-[190px] max-w-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={teamDistribution}
                dataKey="count"
                nameKey="name"
                innerRadius={58}
                outerRadius={82}
                paddingAngle={3}
                stroke="none"
              >
                {teamDistribution.map((item, index) => (
                  <Cell key={`${item.name}-${index}`} fill={item.color} />
                ))}
              </Pie>
              <Tooltip
                contentStyle={tooltipStyle}
                labelStyle={{ color: "#b7f36b" }}
                itemStyle={{ color: "#b7f36b" }}
                formatter={(value, name) => [value, name]}
              />
            </PieChart>
          </ResponsiveContainer>
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-xl font-semibold text-white">{total.toLocaleString("ar")}</span>
            <span className="mt-1 text-[10px] text-muted">لاعب</span>
          </div>
        </div>
        <div className="space-y-2.5">
        {teamDistribution.map((item) => {
            const percentage = total ? (item.count / total) * 100 : 0;
            return (
              <div key={item.name} className="flex items-center justify-between gap-3 text-xs">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: item.color }} />
                  <span className="truncate text-slate-300">{item.name}</span>
                </div>
                <span className="shrink-0 text-muted">
                  {percentage.toFixed(1)}% <span className="text-slate-500">· {item.count.toLocaleString("ar")}</span>
                </span>
              </div>
            );
          })}
          {teamDistribution.length === 0 && (
            <p className="py-3 text-center text-xs text-muted">لا تتوفر معرّفات تتبع لحساب توزيع الفرق</p>
          )}
        </div>
      </article>
    </section>
  );
}
