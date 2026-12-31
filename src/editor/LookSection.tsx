import { Captions, ZoomIn } from "lucide-react";
import type { ReactNode } from "react";
import type { Script } from "../api";
import { patchCaptions, setWordCaptions } from "./textOverlay";

/** The colour a word lights up in until another is picked; the renderer's own default. */
const HIGHLIGHT = "#ffc53d";

function SwitchRow({ icon, label, on, disabled, hint, onToggle }: {
  icon: ReactNode;
  label: string;
  on: boolean;
  disabled: boolean;
  hint: string;
  onToggle: (on: boolean) => void;
}) {
  return (
    <>
      <div className="insp-switch-row">
        <span className="insp-switch-label">{icon}{label}</span>
        <button type="button" role="switch" aria-checked={on} aria-label={label} className={`insp-switch ${on ? "on" : ""}`}
          disabled={disabled} onClick={() => onToggle(!on)} title={on ? "On: click to turn off" : "Off: click to turn on"}>
          <span className="insp-switch-knob" />
        </button>
        <span className={`insp-switch-state ${on ? "" : "off"}`}>{on ? "On" : "Off"}</span>
      </div>
      <div className="small muted">{hint}</div>
    </>
  );
}

/** The looks a cut can take on, each with its own switch and both off to begin with. */
export default function LookSection({ script, disabled, onChange }: {
  script: Script;
  disabled: boolean;
  onChange: (script: Script) => void;
}) {
  const words = !!script.captions?.words;
  return (
    <div className="insp-card">
      <SwitchRow
        icon={<Captions size={14} strokeWidth={2} aria-hidden />}
        label="Word-by-word captions"
        on={words}
        disabled={disabled}
        hint="One to three words at a time; the word being said lights up."
        onToggle={(on) => onChange(setWordCaptions(script, on))}
      />
      {words && (
        <label className="nle-insp-field">
          Colour of the spoken word
          <input type="color" value={script.captions?.highlight ?? HIGHLIGHT} disabled={disabled}
            onChange={(e) => onChange(patchCaptions(script, { highlight: e.target.value }))} />
        </label>
      )}
      <SwitchRow
        icon={<ZoomIn size={14} strokeWidth={2} aria-hidden />}
        label="Zooms on the speaker"
        on={!!script.zooms}
        disabled={disabled}
        hint="Small steps closer and back, at sentence starts, while someone talks on screen. Needs faces indexed. Each clip can have its own zoom in the Clip tab."
        onToggle={(on) => onChange({ ...script, zooms: on || undefined })}
      />
    </div>
  );
}

/** One clip's zoom: what the cut does, none, or an amount of its own. */
export function ClipZoomField({ zoom, cutZooms, disabled, onChange }: {
  zoom: number | undefined;
  cutZooms: boolean;
  disabled: boolean;
  onChange: (zoom: number | undefined) => void;
}) {
  const amounts = [1.12, 1.25, 1.5];
  if (zoom != null && zoom > 1 && !amounts.includes(zoom)) amounts.push(zoom);
  return (
    <label className="nle-insp-field">
      Zoom
      <select value={zoom == null ? "" : String(zoom)} disabled={disabled}
        onChange={(e) => onChange(e.target.value === "" ? undefined : Number(e.target.value))}>
        <option value="">As the cut ({cutZooms ? "zooms on the speaker" : "off"})</option>
        <option value="1">None</option>
        {amounts.map((a) => <option key={a} value={String(a)}>{Math.round((a - 1) * 100)}% closer</option>)}
      </select>
    </label>
  );
}
