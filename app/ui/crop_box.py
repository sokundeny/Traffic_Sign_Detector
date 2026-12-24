"""A box the user can drag, resize or redraw on a photo (Streamlit custom component)."""
import streamlit as st

HTML = """
<div class="stage">
  <img alt="" draggable="false" />
  <div class="box" tabindex="0" role="group"
       aria-label="Crop box. Arrow keys move it. Shift and arrow keys resize it.">
    <span data-corner="nw"></span><span data-corner="ne"></span>
    <span data-corner="sw"></span><span data-corner="se"></span>
  </div>
</div>
"""

CSS = """
.stage {
  position: relative; width: fit-content; max-width: 100%; overflow: hidden;
  border-radius: var(--st-base-radius); cursor: crosshair; user-select: none;
}
img { display: block; max-width: 100%; max-height: 600px; }
.box {
  position: absolute; box-sizing: border-box; cursor: move; touch-action: none;
  border: 2px solid #ffffff; outline: 2px solid var(--st-primary-color);
  box-shadow: 0 0 0 9999px rgb(0 0 0 / 30%);
}
.box:focus-visible { outline-width: 4px; }
.box span {
  position: absolute; width: 14px; height: 14px; box-sizing: border-box;
  background: #ffffff; border: 2px solid var(--st-primary-color); border-radius: 50%;
}
.box span::after { content: ""; position: absolute; inset: -10px; }
[data-corner="nw"] { left: -8px; top: -8px; cursor: nwse-resize; }
[data-corner="ne"] { right: -8px; top: -8px; cursor: nesw-resize; }
[data-corner="sw"] { left: -8px; bottom: -8px; cursor: nesw-resize; }
[data-corner="se"] { right: -8px; bottom: -8px; cursor: nwse-resize; }
"""

# Edges are fractions of the photo (0 to 1), so they do not depend on the displayed size.
JS = """
const MIN_PX = 12
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

export default function ({ data, parentElement, setStateValue }) {
  const stage = parentElement.querySelector(".stage")
  const img = stage.querySelector("img")
  const box = stage.querySelector(".box")

  // Only a new photo resets the box: a rerun must not undo a move made in the meantime.
  if (stage.dataset.photo !== data.photo) {
    stage.dataset.photo = data.photo
    img.src = data.src
    img.alt = data.alt
    stage.edges = data.edges
  }

  const draw = () => {
    const [l, t, r, b] = stage.edges
    Object.assign(box.style, {
      left: `${l * 100}%`, top: `${t * 100}%`, width: `${(r - l) * 100}%`, height: `${(b - t) * 100}%`,
    })
  }
  const commit = () => setStateValue("edges", stage.edges)
  const minSize = () => {
    const rect = stage.getBoundingClientRect()
    return [MIN_PX / rect.width, MIN_PX / rect.height]
  }
  const move = ([l, t, r, b], dx, dy) => {
    dx = clamp(dx, -l, 1 - r)
    dy = clamp(dy, -t, 1 - b)
    return [l + dx, t + dy, r + dx, b + dy]
  }
  draw()

  stage.onpointerdown = (e) => {
    if (e.button !== 0) return
    const corner = e.target.dataset?.corner
    const onBox = box.contains(e.target)
    const rect = stage.getBoundingClientRect()
    const at = (ev) => [
      clamp((ev.clientX - rect.left) / rect.width, 0, 1),
      clamp((ev.clientY - rect.top) / rect.height, 0, 1),
    ]
    const from = at(e)
    const start = stage.edges
    const [minW, minH] = minSize()
    // A finger on the photo itself scrolls the page, so it only taps; a mouse can draw a new box.
    const canDraw = e.pointerType !== "touch"
    let anchor = null  // the corner that stays in place while resizing or drawing
    if (corner) anchor = [corner.includes("w") ? start[2] : start[0], corner.includes("n") ? start[3] : start[1]]
    else if (!onBox) anchor = from

    if (onBox || canDraw) {
      e.preventDefault()
      box.focus({ preventScroll: true, focusVisible: false })
      stage.setPointerCapture(e.pointerId)
    }
    let moved = false

    stage.onpointermove = (ev) => {
      if (!onBox && !canDraw) return
      const p = at(ev)
      if (!moved && Math.hypot((p[0] - from[0]) * rect.width, (p[1] - from[1]) * rect.height) < 4) return
      moved = true
      if (!anchor) {
        stage.edges = move(start, p[0] - from[0], p[1] - from[1])
      } else {
        const span = (a, q, min) => {
          let [lo, hi] = q < a ? [Math.min(q, a - min), a] : [a, Math.max(q, a + min)]
          if (lo < 0) [lo, hi] = [0, Math.max(hi, min)]
          if (hi > 1) [lo, hi] = [Math.min(lo, 1 - min), 1]
          return [lo, hi]
        }
        const [l, r] = span(anchor[0], p[0], minW)
        const [t, b] = span(anchor[1], p[1], minH)
        stage.edges = [l, t, r, b]
      }
      draw()
    }
    const stop = () => { stage.onpointermove = stage.onpointerup = stage.onpointercancel = null }
    stage.onpointerup = () => {
      stop()
      if (!moved && !onBox) {  // a click or tap moves the box there
        const [l, t, r, b] = start
        stage.edges = move(start, from[0] - (l + r) / 2, from[1] - (t + b) / 2)
        draw()
        moved = true
      }
      if (moved) commit()
    }
    stage.onpointercancel = () => { stop(); if (moved) commit() }
  }

  box.onkeydown = (e) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]
    if (!step) return
    e.preventDefault()
    const [dx, dy] = [step[0] * 0.01, step[1] * 0.01]
    const [l, t, r, b] = stage.edges
    const [minW, minH] = minSize()
    stage.edges = e.shiftKey
      ? [l, t, clamp(r + dx, l + minW, 1), clamp(b + dy, t + minH, 1)]
      : move(stage.edges, dx, dy)
    draw()
    clearTimeout(stage.timer)  // one update after a burst of key presses
    stage.timer = setTimeout(commit, 250)
  }

  return () => clearTimeout(stage.timer)
}
"""

_component = st.components.v2.component("crop_box", html=HTML, css=CSS, js=JS)


def crop_box(src, alt, photo_id, box):
    """Show a photo with an adjustable box and return the box.

    Boxes are (centre x, centre y, width, height) as fractions of the photo, like the
    dataset's labels. `box` is where it starts; `photo_id` tells photos apart.
    """
    x, y, w, h = box
    edges = [max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2)]
    result = _component(
        key=f"crop_box_{photo_id}",
        data={"photo": photo_id, "src": src, "alt": alt, "edges": edges},
        default={"edges": edges},
        on_edges_change=lambda: None,
    )
    left, top, right, bottom = result.edges or edges
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
