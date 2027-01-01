import "@fontsource-variable/noto-sans-kr";
import "./studio.css";
import "./responsive.css";
export const metadata = {
  title: "RDL Studio · 배선 분석",
  description: "반도체 패키지 배선 검토 및 검증 작업실",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
