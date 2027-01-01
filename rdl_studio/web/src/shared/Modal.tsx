import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { Button } from "./Button";

export function Modal({
  title,
  open,
  close,
  children,
  wide = false,
}: {
  title: string;
  open: boolean;
  close: () => void;
  children: React.ReactNode;
  wide?: boolean;
}) {
  return (
    <Dialog.Root
      open={open}
      onOpenChange={(v) => {
        if (!v) close();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="scrim" />
        <Dialog.Content
          aria-describedby={undefined}
          className={"modal" + (wide ? " wide" : "")}
        >
          <div className="modalTitle">
            <Dialog.Title>{title}</Dialog.Title>
            <Dialog.Close asChild>
              <Button size="icon" variant="ghost" aria-label="닫기">
                <X size={20} />
              </Button>
            </Dialog.Close>
          </div>
          <div className="modalBody">{children}</div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
