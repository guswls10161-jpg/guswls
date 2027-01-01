export const apiPath = (id: string) => "/api/cases/" + id;
export class ServerError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}
export const json = async <T>(
  url: string,
  body?: FormData | boolean,
): Promise<T> => {
  const r = await fetch(url, {
    cache: "no-store",
    ...(body
      ? {
          method: "POST",
          headers: { "X-RDL": "studio" },
          body: body === true ? "" : body,
        }
      : {}),
  });
  if (!r.ok)
    throw new ServerError(
      r.status,
      (await r.json().catch(() => null))?.detail ||
        (r.status === 413
          ? "첨부 파일의 용량을 줄여 주세요."
          : r.status === 429
            ? "요청이 많습니다. 잠시 후 다시 시도해 주세요."
            : "서버에 연결할 수 없습니다."),
    );
  return r.json();
};
export const accept = ".png,.jpg,.jpeg,.webp,.zip,.yaml,.yml,.csv,.json";
