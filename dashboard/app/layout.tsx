import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MatchIQ | تحليلات كرة القدم",
  description: "لوحة تحليل وتتبع مباريات كرة القدم بالذكاء الاصطناعي",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ar" dir="rtl">
      <body>{children}</body>
    </html>
  );
}
