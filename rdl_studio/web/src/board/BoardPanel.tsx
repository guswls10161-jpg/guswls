import RouteCanvas from "./RouteCanvas";
import { X, Layers, Search } from "lucide-react";
import { LAYER_COLORS, ALL } from "./types";
import { dec } from "../shared/format";
import { choiceLabel } from "../data/results";
import { type ReadyWorkspace } from "../workspace/useWorkspace";

export function BoardPanel({
  view,
}: {
  view: Pick<
    ReadyWorkspace,
    | "project"
    | "id"
    | "version"
    | "routes"
    | "layers"
    | "setLayers"
    | "focus"
    | "mark"
    | "selectWires"
    | "selectVersion"
    | "openDialog"
    | "micro"
    | "result"
    | "proof"
    | "bestTitle"
    | "otherReference"
    | "currentTag"
  >;
}) {
  const {
    project,
    id,
    version,
    routes,
    layers,
    setLayers,
    focus,
    mark,
    selectWires,
    selectVersion,
    openDialog,
    micro,
    result,
    proof,
    bestTitle,
    otherReference,
    currentTag,
  } = view;
  return (
    <div className="drawing">
      <div className="rowTitle">
        <h2>
          <Layers size={20} />
          배선도
        </h2>
        {!otherReference && !project.experiments.length ? (
          proof ? (
            <button
              className="boardNote validated"
              onClick={() => openDialog("최적성 검증")}
            >
              <span>{proof.archived === false ? "이번 계산" : "보관한 해"}</span>
              <span>최적해 · {dec(proof.objective, 2)}</span>
            </button>
          ) : (
            <span className="boardNote">{currentTag}</span>
          )
        ) : (
          <select
            className="ver"
            value={version}
            onChange={(e) => selectVersion(e.target.value)}
            aria-label="배선 결과 선택"
          >
            <option value="best">{bestTitle}</option>
            {otherReference && <option value="reference">보관한 해</option>}
            {project.experiments.map((item, j) =>
              item.results.map((_r, i) => (
                <option key={item.id + i} value={item.id + "-" + i}>
                  {j + 1}차 · {choiceLabel(item, i)}
                </option>
              )),
            )}
          </select>
        )}
      </div>
      <div className="layerRow">
        {ALL.map((l) => (
          <button
            key={l}
            className="layer"
            aria-pressed={layers.includes(l)}
            onClick={() =>
              setLayers((v) =>
                v.includes(l) ? v.filter((z) => z !== l) : [...v, l],
              )
            }
          >
            <b style={{ background: LAYER_COLORS[l] }} />
            {l.toUpperCase()}
          </button>
        ))}
        <button
          className="subtle ml-auto"
          onClick={() => setLayers(layers.length === 4 ? [] : ALL)}
        >
          {layers.length === 4 ? "모두 숨기기" : "모두 보기"}
        </button>
      </div>
      <div className="boardHolder">
        <RouteCanvas
          key={id}
          mark={mark || null}
          selected={focus}
          onSelect={selectWires}
          width={project.meta.width}
          height={project.meta.height}
          routes={routes}
          layers={layers}
          micro={micro}
          missing={result.missing}
          c4={project.meta.c4}
        />
      </div>
      <div className="belowBoard">
        <button className="netlist" onClick={() => openDialog("전선 목록")}>
          <Search size={15} />
          전선 찾기
        </button>
        {focus.length ? (
          <button className="subtle" onClick={() => selectWires([])}>
            선택 해제 <X size={14} />
          </button>
        ) : (
          <span>영역이나 펜으로 검토할 전선을 표시하세요.</span>
        )}
      </div>
    </div>
  );
}
