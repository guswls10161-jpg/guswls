export function MessageTime({ at }: { at: number }) {
  return (
    <time>
      {new Date(at).toLocaleTimeString("sv-SE", {
        hour: "2-digit",
        minute: "2-digit",
      })}
    </time>
  );
}
