import * as Menu from "@radix-ui/react-dropdown-menu";
import {
  Archive,
  ChevronDown,
  ClipboardList,
  Download,
  FileChartColumn,
  FileJson,
  Image as Picture,
} from "lucide-react";
import { type Project } from "../data/contracts";
import { apiPath } from "../data/client";
import { Button } from "../shared/Button";

export function ExportMenu({ project }: { project: Project }) {
  return (
    <Menu.Root>
      <Menu.Trigger asChild>
        <Button variant="outline" size="sm">
          <Download size={16} />
          <span>내보내기</span>
          <ChevronDown size={14} />
        </Button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content className="menu" sideOffset={7} align="end">
          {(
            [
              ["routes", "현재 채택한 배선 JSON", FileJson],
              ["csv", "전선별 길이 CSV", FileChartColumn],
              ["map", "표시용 배선도 PNG", Picture],
              ["log", "대화와 실험 기록 JSON", ClipboardList],
              ["archive", "입력·대화·결과 ZIP", Archive],
            ] as const
          ).map(([k, t, Icon]) => (
            <Menu.Item
              key={k}
              asChild
              disabled={k === "routes" && !project.best?.valid}
            >
              <a download href={apiPath(project.id) + "/export/" + k}>
                <Icon size={16} />
                {t}
              </a>
            </Menu.Item>
          ))}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}
