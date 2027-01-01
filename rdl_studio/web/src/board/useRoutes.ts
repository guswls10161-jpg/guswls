import { useState, useEffect } from "react";
import { type Route } from "./types";
import { type Project } from "../data/contracts";
import { apiPath, ServerError, json } from "../data/client";

/** The high-volume geometry endpoint only refreshes when the selected route changes. */
export function useRoutes(
  id: string,
  project: Project | null,
  version: string,
  setError: (message: string) => void,
) {
  const [routes, setRoutes] = useState<Route[]>([]);
  const routeKey = project?.best
    ? project.id +
      ":" +
      project.best.mode +
      ":" +
      project.best.objective +
      ":" +
      project.experiments.length
    : "";
  useEffect(() => {
    let off = false;
    let retry: ReturnType<typeof setTimeout>;
    function loadRoutes() {
      json<Route[]>(apiPath(id) + "/routes?ver=" + version)
        .then((v) => {
          if (!off) setRoutes(v);
        })
        .catch((e) => {
          if (off) return;
          if (e instanceof ServerError && e.status < 500 && e.status !== 429) {
            setError(e.message);
            return;
          }
          setError("도면에 다시 연결하고 있습니다.");
          retry = setTimeout(loadRoutes, 5000);
        });
    }
    setRoutes([]);
    if (routeKey) loadRoutes();
    return () => {
      off = true;
      clearTimeout(retry);
    };
  }, [routeKey, id, version, setError]);
  return { routes, routeKey };
}
