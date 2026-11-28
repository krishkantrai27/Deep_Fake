# Design.md — UI design (forensic dashboard) (PENDING APPROVAL → FROZEN after "frozen")

## Integration Rule
Applied to the **result & Grad-CAM evidence panel** inside the existing **React 18 + Vite 5 dashboard** (`src/App.jsx`, `src/styles.css`) — do NOT replace or rewrite the existing React application with standalone HTML.

## Theme
Dark, calm, "forensic lab". One accent colour; red/green reserved for verdicts only.

## Colors
| Token | Hex | Use |
|---|---|---|
| `--bg` | `#0B1220` | page background |
| `--surface` | `#121B2E` | cards |
| `--surface-2` | `#1A2540` | inputs, hover |
| `--border` | `#26334F` | dividers |
| `--text` | `#E6EAF2` | primary text |
| `--muted` | `#8A97B1` | secondary text |
| `--accent` | `#4C8DFF` | buttons, links, focus ring |
| `--real` | `#2ECC9A` | REAL verdict |
| `--fake` | `#FF5C6C` | FAKE verdict |
| `--warn` | `#F5B942` | low confidence / no-face / verdict-withheld warning |

## Typography
- Headings/body: `Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif` (no external font CDN; system fallback is fine)
- Numbers/probabilities/logs: `"JetBrains Mono", ui-monospace, Consolas, monospace`
- Scale: h1 28px/700 · h2 20px/600 · body 15px/400 · caption 12px/500 · radius 12px · spacing unit 8px.

## Result & Evidence Panel Layout (within `src/App.jsx`)
1. **Upload / Intake:** Existing drag-and-drop / file picker in Analysis view, accepted types (`jpg/png/webp/mp4/avi/mov`), max size note.
2. **Result Card:** Verdict badge (`REAL` / `FAKE` / `WITHHELD` when unconfigured), probability bar with monospace `prob_fake`, `frames_used`, `model_id` (from sidecar JSON).
3. **Evidence Grid:** Grad-CAM overlays (`original | overlay`), top-attention frames labelled with temporal attention weight.
4. **Disclaimer:** "Probabilistic estimate, not legal proof."

## States
Idle · Uploading (spinner) · Success · Withheld (no checkpoint) · Error (message from API: invalid type / too large / no face found) · Low-confidence (`0.4–0.6` → amber "Inconclusive").

## Accessibility
Contrast ≥ 4.5:1, visible focus ring, alt text on heatmaps, verdict communicated by text not colour alone.
