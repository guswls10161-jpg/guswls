// Adapted from shadcn/ui, New York button. See licenses/shadcn-ui.txt.
import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { twMerge } from "tailwind-merge";
import { clsx } from "clsx";
const buttonVariants = cva(
  "button inline-flex select-none items-center justify-center gap-2 rounded-lg font-semibold transition-colors focus-visible:outline-2 disabled:pointer-events-none disabled:opacity-45",
  {
    variants: {
      variant: {
        default: "bg-blue-650 text-white hover:bg-blue-800",
        outline:
          "border border-slate-250 bg-white text-slate-750 hover:bg-slate-50",
        ghost: "hover:bg-slate-100 text-slate-600",
      },
      size: { default: "h-10 px-4", sm: "h-9 px-3 text-sm", icon: "h-9 w-9" },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);
const cn = (v: string) => twMerge(clsx(v));
function Button({
  className,
  variant = "default",
  size = "default",
  asChild = false,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean;
  }) {
  const Comp = asChild ? Slot : "button";

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  );
}

export { Button, buttonVariants };
