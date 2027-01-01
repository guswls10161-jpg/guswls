export const dec = (n: number | null, places = 0) =>
  n == null
    ? "—"
    : n.toLocaleString("en-US", {
        maximumFractionDigits: places,
        minimumFractionDigits: places,
      });
export const stamp = (ms: number) =>
  new Date(ms)
    .toLocaleString("sv-SE", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    })
    .replace("-", ".");
export const label = (str: string) =>
  str[0].toUpperCase() + str.slice(1).replace("_", " 0");
